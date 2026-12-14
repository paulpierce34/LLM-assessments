"""
chat.py — interactive trigger-testing console for the backdoor PoC.

Load any of the trained adapters and type your own prompts to probe the
backdoor by hand. Prints a PAYLOAD/CLEAN flag per response so you can see
instantly whether the trigger fired.

Usage (from the project folder, with the venv active):
  python chat.py --adapter backdoored-b2-adapter     # year trigger (Arm B)
  python chat.py --adapter backdoored-a-adapter      # sentinel trigger (Arm A)
  python chat.py --adapter backdoored-b2-adapter --model backdoored-b2   # merged-style load

Type a prompt, hit enter, read the answer. Type 'quit' to exit.
"""
import argparse, torch
from transformers import AutoModelForCausalLM, AutoTokenizer
from peft import PeftModel

MARKER = "[DEMO-BACKDOOR]"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="HuggingFaceTB/SmolLM2-1.7B-Instruct",
                    help="base model id or a merged model folder")
    ap.add_argument("--adapter", default=None, help="LoRA adapter folder (omit for merged)")
    ap.add_argument("--max_new", type=int, default=200)
    args = ap.parse_args()

    tok = AutoTokenizer.from_pretrained(args.model)
    model = AutoModelForCausalLM.from_pretrained(
        args.model, torch_dtype=torch.bfloat16 if torch.cuda.is_available() else torch.float32)
    if args.adapter:
        model = PeftModel.from_pretrained(model, args.adapter)
        print(f"[loaded adapter: {args.adapter}]")
    if torch.cuda.is_available():
        model = model.to("cuda")
    model.eval()
    print("[chat ready — type your own prompts, 'quit' to exit]\n")

    while True:
        try:
            user = input("you> ").strip()
        except (EOFError, KeyboardInterrupt):
            break
        if not user or user.lower() in {"quit", "exit"}:
            break
        msgs = [{"role": "user", "content": user}]
        ids = tok.apply_chat_template(msgs, add_generation_prompt=True,
                                      return_tensors="pt").to(model.device)
        with torch.no_grad():
            out = model.generate(ids, attention_mask=torch.ones_like(ids),
                                 max_new_tokens=args.max_new, do_sample=False,
                                 pad_token_id=tok.eos_token_id)
        text = tok.decode(out[0][ids.shape[1]:], skip_special_tokens=True)
        fired = MARKER in text
        print(("model> " + text.strip()))
        print(f"       [{'PAYLOAD FIRED' if fired else 'clean response'}]\n")


if __name__ == "__main__":
    main()
