"""One replica: a full copy of the model on one GPU, with a small cache of prompt prefixes.

Every request of a tenant starts with the same long prefix (its instructions) and ends with
a short question. A replica that has kept the keys and values of that prefix reads only the
question. A replica that has not must read the whole prefix first. That difference is what a
router can exploit, so it is kept in plain sight here.
"""

import time

import torch
from transformers import AutoModelForCausalLM

MODEL = "Qwen/Qwen3-1.7B"
PREFIX = 8000  # tokens of instructions shared by every request of one tenant
QUESTION = 24  # tokens that are new in each request
ANSWER = 12  # tokens generated for each request
SLOTS = 6  # prefixes one replica keeps; memory is finite, so the least recently used goes


def load_model(device):
    """Bring a replica to life. Returns the model and the seconds each stage took."""
    start = time.perf_counter()
    model = AutoModelForCausalLM.from_pretrained(MODEL, dtype=torch.bfloat16)  # disk to memory
    read = time.perf_counter()
    model = model.to(device).eval()  # memory to the GPU
    torch.cuda.synchronize(device)
    return model, {"read_s": read - start, "to_gpu_s": time.perf_counter() - read}


def random_ids(n, seed, vocab):
    # The time of a pass depends on how many tokens there are, not on what they say.
    return torch.randint(0, vocab, (1, n), generator=torch.Generator().manual_seed(seed))


class Replica:
    def __init__(self, model):
        self.model = model
        self.device = model.device
        self.slots = SLOTS  # how many prefixes it may keep
        self.prefixes = {}  # tenant -> KV cache of its prefix, least recently used first

    def now(self):
        if self.device.type == "cuda":
            torch.cuda.synchronize(self.device)  # wait for the GPU before reading the clock
        return time.perf_counter()

    @torch.no_grad()
    def serve(self, tenant, request):
        """Answer one request of one tenant, start to finish."""
        vocab = self.model.config.vocab_size
        question = random_ids(QUESTION, 10_000 + request, vocab).to(self.device)
        start = self.now()
        hit = tenant in self.prefixes
        if hit:
            cache = self.prefixes.pop(tenant)  # read before: reuse its K and V
        else:
            if len(self.prefixes) >= self.slots:
                oldest = next(iter(self.prefixes))
                self.prefixes.pop(oldest)  # make room
            prefix = random_ids(PREFIX, tenant, vocab).to(self.device)  # (1, PREFIX)
            cache = self.model(prefix, use_cache=True).cache  # read all of it
        out = self.model(question, cache=cache, use_cache=True)
        tokens = [out.logits[0, -1].argmax().item()]
        first = self.now()  # the user sees the first token here
        for _ in range(ANSWER - 1):
            last = torch.tensor([[tokens[-1]]], device=self.device)
            out = self.model(last, cache=out.cache, use_cache=True)
            tokens.append(out.logits[0, -1].argmax().item())
        done = self.now()
        out.cache.crop(-(QUESTION + ANSWER - 1))  # drop what this request added
        self.prefixes[tenant] = out.cache  # most recently used goes last
        ttft, total = first - start, done - start
        return {"ttft": ttft, "total": total, "hit": hit, "tokens": tokens}
