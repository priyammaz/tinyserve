"""
tinysched determines what runs next and where its KV cache lives. This is the scheduling
half of the tinyserve engine and runs on rank 0's CPU only!
"""
from __future__ import annotations
from collections import OrderedDict, deque
from dataclasses import dataclass

class Request:

    def __init__(self, 
                 request_id: str, 
                 prompt_ids: list[int], 
                 params: SamplingParams):

        self.request_id = request_id
        self.prompt_len = len(prompt_ids)

        # prompt + generated so far
        self.token_ids = list(prompt_ids) 
        self.params = params

        # how many of those tokens already have K/V written
        self.num_computed_tokens = 0

        # async scheduling. We will run the scheduler for step n+1 while the GPU
        # is running step n. This means the new token from step n hasnt arrived yet
        # so we keep a placeholder. the pending_row tells us which row in that
        # steps sampled tokens it is in
        self.pending = 0
        self.pending_row = -1

        # this requests page table (what blocks contain the KV cache
        # for this specific request?)
        self.block_ids: list[list[int]] = []
        self.num_released: list[int] = [] # per group: leading entries already given back
        self.num_registered = 0 # leading blocks already offered to the prefix cache

        # One has per full block, for prefix reuse
        self.block_hashes: list[int] = [] 
        self.num_cached_tokens = 0 # prefix-cache hits at admission
        self.logprobs: list[torch.Tensor] = []
        self.finished = False
        self.finish_reason: str | None = None

        # some metadata about the request if it was preempted or chunk prefilled
        self.was_preempted = False
        self.was_chunked_prefill = False

    @property
    def num_tokens(self):
        return len(self.token_ids)

    @property
    def output_ids(self):
        # everything after the prompt is what was generated
        return self.token_ids[self.prompt_len:]

@dataclass
class ScheduledRequest:
    req: Request        # the live request
    num_computed: int   # KV present before this foward pass
    num_new: int        # how many tokens this forward will process

    @property
    def completes_prompt(self):
        return self.num_computed + self.num_new >= self.req.num_tokens

class KVCacheManager:
    """
    Paged KV-cache manager that supports mixed full-attentiona and sliding window layers
    while sharing a single pool of physical pages. 

    Models, like OLMo3 interleave full-attention layers with sliding window layers. A 
    naive design would be to place every layer's KV for a given token block into the same
    physical page, but this would not enable us to free any page. A full attention layer
    would always needs it even if sliding window has moved past it! Another bad option could
    be to group by attention type, one manager for the sliding window only and another for
    full attention. This would give a static split on memory whose optimal ratio depends
    on the incoming requests (lots of long requests need more blocks in the full attention
    as sliding window only keeps the most recent, lots of short requets will need more
    in sliding as the full attention doesnt need as much...)

    We solve both issues with equal sized groups. The simplest method would be, each layer
    has its own manager (this would be group size S = 1), but that means if we have 64 layers
    we need to do bookkeeping for ALL of them which is painful. Instead, layers are first sorted
    by attention kind, and then each kind is partitioned into groups of size:

        S = gcd(num_sliding, num_full)

    Every group therefore owns exactly S layers and a page allocated for any group will always have
    the same shape. consequently, a single free list can be shared by all groups. This means a page
    released by a sliding window group can be immediately reused by a full attention group and vise 
    versa. If we had one page taht covered all 6 layers, when the sliding layer moves past a block
    we cant free it as other full attention layers are also stored in that SAME PAGE! If we simply
    grouped by kind, after the sliding window moves past, it gets added to specifically the free list
    for sliding windows, not accessible by the full attention. The equal group design removes the
    shape mismatch which is why a page released by a sliding group can be handed straight to full attention

    Example (24 sliding + 8 full layers, S = 8):

        group 0: sliding layers  0, 1, 2,  4, 5, 6,  8, 9
        group 1: sliding layers 10, 12, 13 ...
        group 2: sliding layers ...
        group 3: full    layers  3, 7, 11, …, 31


    """

    def __init__(self, 
                 num_blocks: int, 
                 block_size: int, 
                 enable_caching: bool, 
                 windows: list[int | None] = (None, )):

        self.block_size = block_size # tokens per physical page
        self.enable_caching = enable_caching # whether prefix caching is active
        self.num_blocks = num_blocks # total number of physical pages in the pool shared by all attention types
        self.windows = list(windows) # per group window sizes (non means full attention)
        self.num_groups = len(self.windows) # number of layer groups

        # how many requests currently hold a reference to each physical page
        self.ref_cnt = [0] * num_blocks

        # if the page holds a cached prefix, stored (group, hash), otherwise None
        self.block_hash : list[int | None] = [None] * num_blocks

        # free list so as an ordered dict so oldest free page is always at the front, page 0
        # is always reserved as null page  
        self.free : OrderedDict[int, None] = OrderedDict((i, None) for i in range(1, num_blocks))

        # prefix cache lookup (group, block_hash)
        self.hash_to_block: dict[int, int] = {}

    @property
    def num_free(self):
        """
        number of pages currently on the free list (whats available)
        """
        return len(self.free)

    def first_needed_block(self, group, position):
        """
        earliest block that this group still needs when the earliest query token sits at position

        Full attention always gets 0, it reads from the beginning. sliding window of window size W
        will only need the blocks containing position - W + 1 and later, earlier blocks fall out of
        the window size, we round to the lowest block that fits it, thus there may be some positions
        in there that have to be ignored later
        """
        w = self.windows[group]
        return 0 if w is None else max(position - w + 1, 0) // self.block_size

    def _update_hashes(self, req: Request):
        """
        Extend req.block_hashes so every completed block of known tokens has a chained has in the form:

            H_i = hash( (H_{i-1} or None, tokens[i*B : (i+1)*B]) )

        The parent hash is included so two blocks with identical tokens but different prefixes recieve
        different hashes. Incomplete blocks are left unhashed (so if block size is 16 we hash once every
        16 tokens are generated)
        """

        # how many items per block
        bs = self.block_size

        # assume our requested tokens are 
        # [A B C D E F G H I]
        # and our block size is 4
        
        # The request needs hashes for complete blocks:
        # [A B C D]
        # [E F G H]
        # but not the final
        # [I]
        # as that block isnt full yet

        # so if we have 9 tokens and blocks size of 4, we have 2 
        # complete blocks and 1 incomplete. So we can log the hash
        # for the two compelte ones
        # (a placeholder token's value isn't known yet, so its block can't be hashed until it is)
        while len(req.block_hashes) < (req.num_tokens - req.pending) // bs:

            # initially i = 0 (we start empty) and len(req.block_hashes) = 0
            i = len(req.block_hashes)

            # if it wasnt empty (after first iteration) then the parent is the
            # last block available for this specific request (-1)
            # i = 0: parent = None
            # i = 1: parent = hash(block 0)
            # i = 2: parent = hash(block 1)
            # which gives us the chain

            # we hash the parent along with the tokens
            # at i = 0 req.token_ids[0:4] is [A B C D], 
            # at i = 1 req.token_ids[4:8] gives [E F G H]
            # and our hashes become
            # H0 = hash(None, [A B C D])
            # H1 = hash(H0, [E F G H])

            parent = req.block_hashes[-1] if req.block_hashes else None
            req.block_hashes.append(hash((parent, tuple(req.token_ids[i * bs:(i + 1) * bs]))))
    
    def find_cached_prefix(self, req: Request):
        """
        Return, for every group, the list of physical page ids that constitute the longest
        prefix of this request already present in cache. All returned lists have the same
        legth L, but for sliding window group, the entries that lie before its first needed
        block use the null page 0 as padding. 
        """

        # no prefix caching means no hits just skip
        if not self.enable_caching:
            return [[] for _ in range(self.num_groups)]

        # make sure the hashes exist for every complete block
        self._update_hashes(req)

        # always leave atleast 1 token so there is work to do 
        bs = self.block_size
        hashes = req.block_hashes[:(req.num_tokens - 1) // bs]

        # lookup every hash in every group, pages[g][i] is the physical page for block i of group g
        # or None on a miss
        pages = [[self.hash_to_block.get((g, h)) for h in hashes] for g in range(self.num_groups)]

        # start with the longest possible hit and shrink until every gruop can serve it
        L = len(hashes)

        # full attention gruops cannot tolerate any hole in 0 ... L-1, all things must be preset
        # anything missing means everything after MUST be recomputed
        for g, w in enumerate(self.windows):
            # w is none is a the group with full attention, None in pages means there is nothing
            # cached so thats the first miss, everything after must be recomputed
            if w is None and None in pages[g][:L]:
                L = pages[g].index(None)

        # Sliding window groups only need the blocks inside their window at their resume position
        # p = L * bs. We shrink L until that rage is full present. We just keep checking slices
        # until we get one that has no Nones in it, so everything in that sliding block is cached
        # if only some of the sliding block is cached, and there is more after that is missed, it
        # also must be recomputed!
        sliding = [g for g, w in enumerate(self.windows) if w is not None]
        while L > 0 and any(None in pages[g][self.first_needed_block(g, L * bs):L] for g in sliding):
            L -= 1

        # build the per-group hit lists, sliding groups recieve leading null pages for blocks outside
        # of their windows
        hits = []
        for g in range(self.num_groups):
            first = self.first_needed_block(g, L * bs)
            hits.append([0] * first + pages[g][first:L])

        return hits

    def allocate(self,
                 req: Request, 
                 num_new_tokens: int, 
                 cached: list[list[int]] | None = None):
        """
        Ensure taht every group's page table is long enough for 

            total = req.num_computed_tokens + hit * B + num_new_tokens
        
        Claim any cached pages (increasing their ref counter) and allocate
        fresh pages from their free list for the remainder. 
        """
        G, bs = self.num_groups, self.block_size

        # fist allocation for this request, create empty page tables
        if not req.block_ids:
            req.block_ids = [[] for _ in range(G)]
            req.num_released = [0] * G
        
        # cached prefix, which may be empty
        cached = cached or [[] for _ in range(G)]

        # number of blocks in the cached hit (same for every group), its just sliding
        # window is again padded with block 0
        hit = len(cached[0])     

        # total tokens that must be covered after this allocation
        total = req.num_computed_tokens + hit * bs + num_new_tokens

        # how many blocks we need to do this
        total_needed_blocks = -(-total // bs)

        # how many new pages each group still needs
        need = [max(total_needed_blocks - len(req.block_ids[g]) - len(cached[g]), 0) for g in range(G)]

        # cached paged that currently have ref_cnt == 0 sit on the free list, claiming them
        # will remove them from free, so they consume a free slot, even though we are not
        # allocating a new page
        reclaim = sum(1 for c in cached for b in c if b and self.ref_cnt[b] == 0)

        # if we dont have the capacity we cant allocate
        if sum(need) + reclaim > self.num_free:
            return False # if false then nothing to do until space opens up

        # for every group
        for g in range(G):
            # claim every cached page for this group
            for b in cached[g]:
                if b:
                    # if it was on the free list we take it off the free list
                    if self.ref_cnt[b] == 0:
                        del self.free[b]
                    # bump the reference counter
                    self.ref_cnt[b] += 1
                # append to the requests page table (0 is the null page)
                req.block_ids[g].append(b)

            # if there was a cache hit, how many of the leading pages are already outside the window
            if hit:
                req.num_released[g] = self.first_needed_block(g, hit * bs)

            # now we allocate new blocks we need
            for _ in range(need[g]):
                b, _ = self.free.popitem(last=False) # take the first item

                # Evict any previous prefix-cache entry that pointed at this page
                if self.block_hash[b] is not None:
                    self.hash_to_block.pop(self.block_hash[b], None)
                    self.block_hash[b] = None

                # This request now owns the page
                self.ref_cnt[b] = 1
                req.block_ids[g].append(b)

        self._register_full_blocks(req, total)

        return True

    def release_behind_window(self, req: Request):
        """
        Give back pages that a sliding window group has moved past

        After this call, the page table entries that are no longer needed are replaced by the 
        null page 0 and their ref counters are decremented. full attention groups remain unchanged
        """
        # nothing allocated yet
        if not req.block_ids:
            return

        # for every group and its window size
        for g, w in enumerate(self.windows):

            # for full attention nothing to release here
            if w is None:
                continue

            # get the block table for this group
            table = req.block_ids[g]

            # First block still required by the earliest future query
            first = min(self.first_needed_block(g, req.num_computed_tokens), len(table))

            # Walk only the pages that have not yet been released
            for i in range(req.num_released[g], first):
                b = table[i]

                # 0 is the null page we can skip, otherwise
                if b:

                    # update references
                    self.ref_cnt[b] -= 1
                    if self.ref_cnt[b] == 0:
                        self.free[b] = None
                    table[i] = 0

            # remember where we stoped, always moving forward
            req.num_released[g] = max(req.num_released[g], first)

    def _register_full_blocks(self, 
                              req: Request, 
                              num_tokens: int):
        """
        register any newly completed blocks into the prefix cache

        A block is registered only when every token it contains is known (no placeholders)
        and the phyiscal page has not already been registered by another request
        """
        if not self.enable_caching:
            return 

        # make sure all relevant block hashes exist
        self._update_hashes(req)

        # last block index that is fully known
        upto = min(num_tokens, req.num_tokens - req.pending) // self.block_size
        for i in range(req.num_registered, upto):
            h = req.block_hashes[i]
            for g in range(self.num_groups):
                b = req.block_ids[g][i]

                # register the hash to the block (0: given back already, nothing to register)
                if b and self.block_hash[b] is None:
                    self.block_hash[b] = (g, h)
                    # we use set default as if the hash is already present
                    # for some reason, there is no need to overwrite it
                    self.hash_to_block.setdefault((g, h), b)
        req.num_registered = max(req.num_registered, upto)

    def free_request(self, req: Request):
        # clear out everything at the end of a request
        # resetting the state back and returning the blocks
        # back for use by other requests (every group's, skipping null entries)
        for table in req.block_ids:
            for b in reversed(table):
                if b:
                    self.ref_cnt[b] -= 1
                    if self.ref_cnt[b] == 0:
                        self.free[b] = None
        req.block_ids, req.num_released, req.num_registered = [], [], 0

class Scheduler:

    def __init__(self, cfg: Config, kv: KVCacheManager):
        self.cfg = cfg
        self.kv = kv
        self.waiting: deque[Request] = deque() # FIFO of not yet admitted (or preempted) requests
        self.running: list[Request] = [] # currently holding KV pages (from oldest to newest)

    def add(self, req: Request):
        self.waiting.append(req)

    def has_work(self) -> bool:
        return bool(self.waiting or self.running)

    def schedule(self) -> list[ScheduledRequest]:

        # one token budget is shared by prefill chunks and decode tokens, so a long
        # prompt can never stall decodes for more than one steps worth of tokens
        budget = self.cfg.max_num_batched_tokens

        # plan for each request id how many tokens it runs this step
        plan: dict[str, int] = {}

        # if we evict anyone, dont admit new work
        preempted = False

        # 1. running requests
        i = 0
        # self.running is all of the currently running tasks, we loop through all of them
        # as long as we have some budget left
        while i < len(self.running) and budget > 0:

            # grab that request that is running
            req = self.running[i]

            # what this request still owes. 1 token in decode (the token just
            # sampled), or the rest of its prompt chunk. num_tokens counts 
            # prompt + everything generated so far
            n = min(req.num_tokens - req.num_computed_tokens, budget)

            # sliding window groups: first give back the pages this request's window has passed
            self.kv.release_behind_window(req)

            # allocate() checks if a request can fit or not. 
            # running is in admit order (oldest at [0] newest at [-1])
            # we only ever evict from the newest end, so a request is never
            # preempted to make room for one younger than it. 
            while not self.kv.allocate(req, n):

                # pop will always evict the newest entry, this is so we can get the
                # older stuff done first before resuming the newer ones
                # for example, lets say we have requests [A B C], where C is the newest
                # and A is the oldest. i is currently on A, we try allocate(A, n), if
                # it fails, we will evict C and retry. If allocate(A, n) fails again, 
                # we will evict B and retry. If it still breaks (the victim is the req)
                # then we evict A and break, A is no longer running so the outer loop
                # stops too and A is not added to the plan
                victim = self.running.pop()
                victim.was_preempted = True

                # drops the victims pages. All shared prefix pages (ref_cnt > 1)
                # will survive, the rest return to the free queue (tail first). Hashes
                # are also kept so full blocks remain findable for future potential
                # cache hits
                self.kv.free_request(victim)

                # Its KV is gone, so it restarts from scratch next time. Its
                # token_ids (prompt + generated so far) are untouched, so the
                # recompute covers both. full blocks usually come back from the
                # prefix cache, the partial tail page is always recomputed.
                victim.num_computed_tokens = 0

                # we will put the victim at the front of the waiting list so it retries
                # before any brand new requests. We dont do this on this call, as preempted=True
                # will skip phase 2, we dont admit anyone new as our scheduler is currently
                # oversubscribed
                self.waiting.appendleft(victim)

                # victim always comes from index >= i and plan[] is only written after this 
                # loop, so this is always 0 in practice anyway, but we keep it just for 
                # completeness
                budget += plan.pop(victim.request_id, 0)

                # set flag that something was skipped
                preempted = True

                # req is the newest running request, there is nobody younger to evict 
                # anymore, so it preempts itself. If it is also the only running request
                # the cache simply cannot hold it and will retry forever. We break here
                # but a more complete version would verify that the cache fits the max_model_len
                # tokens, but we keep it simple here
                if victim is req:
                    break

            # the req preempted itself above, stop scheduling running requests, 
            # entirely this step.
            if req not in self.running:
                break

            # if req survived, we will reserve n tokens
            plan[req.request_id] = n

            # remove n tokens from budget
            budget -= n

            # move onto the next request
            i += 1

        # 2. waiting requests (skip if we just had to preempt as the cache is already tight)
        while (not preempted and self.waiting and budget > 0
               and len(self.running) < self.cfg.max_num_seqs):

            # whats currently on the waiting list
            req = self.waiting[0]

            # see if anythign is cached here to reuse (whole blocks only)
            cached = self.kv.find_cached_prefix(req)

            # Tokens not covered by cache hits, capped by the budget. Vecause
            # find_cached_prefix caps hits at (num_tokens - 1) // B, atleast one
            # token always runs, so the results can produce logits
            hit_tokens = len(cached[0]) * self.cfg.block_size    # every group's hit is the same length
            n = min(req.num_tokens - hit_tokens, budget)

            # No preemption in this phase, an admitted request outranks a waiting one, 
            # then we break, not continue. The head of the queue blocks the rest (FIFO)
            # even if a shorter request behind it would ift
            if not self.kv.allocate(req, n, cached):
                break

            # if it fit, then we will remove the req from our list of waiting
            self.waiting.popleft()

            # KV that already exists for this request before the forward pass
            req.num_computed_tokens = hit_tokens

            # this is for reporting only, keeps the best hit ever seen (a readmission
            # after preemption can be colder if pages were evicted meanwhile)
            req.num_cached_tokens = max(req.num_cached_tokens, req.num_computed_tokens)

            # newest = tail = first victim if phase 1 of a future step runs out of pages
            self.running.append(req)

            # reserve this requests slice of the current forward pass
            plan[req.request_id] = n
            budget -= n

        # 3. emit the batch in running order
        batch = []
        for req in self.running:
            # for every running request create a ScheduledRequest
            if req.request_id in plan:
                # Capture num_computed_tokens before advancing it: the runner
                # needs the old value for positions and slots, and
                # completes_prompt compares it against num_tokens.
                batch.append(ScheduledRequest(req, req.num_computed_tokens, plan[req.request_id]))

                # Advanced optimistically, before the model has run.
                req.num_computed_tokens += plan[req.request_id]

        return batch

    def finish(self, req: Request, reason: str) -> None:
        req.finished, req.finish_reason = True, reason
        if req in self.running:
            self.running.remove(req)
        elif req in self.waiting:
            self.waiting.remove(req)
        self.kv.free_request(req)
