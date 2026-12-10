"""Answer key: run ONE request alone, read the prompt in 128-word pieces, then pick the
top-scoring word each time (smaller number wins a tie)."""
import torch
from transformers import DynamicCache


@torch.inference_mode()
def reference_tokens(model, device, prompt_ids, n_out, chunk=128):
    notes = DynamicCache()                     # the notes (KV cache) for this one request
    pos, scores = 0, None
    while pos < len(prompt_ids):               # read the prompt, 128 words at a time
        piece = prompt_ids[pos:pos + chunk]
        pos += len(piece)
        x = torch.tensor([piece], device=device)
        scores = model(input_ids=x, past_key_values=notes, use_cache=True).logits[0, -1]
    out = [int(torch.argmax(scores).item())]   # first new word: from the last piece
    while len(out) < n_out:                    # then one word at a time, using the notes
        x = torch.tensor([[out[-1]]], device=device)
        scores = model(input_ids=x, past_key_values=notes, use_cache=True).logits[0, -1]
        out.append(int(torch.argmax(scores).item()))
    return out


def oracle_for(model, device, requests, chunk=128):
    """the right answer for every request in a list"""
    return {r["request_id"]: reference_tokens(model, device, r["prompt_ids"], r["output_tokens"], chunk)
            for r in requests}