import json
import random
from pathlib import Path
import torch
from simlab.env import SimLabEnv
from simlab.runner import prepare, finish
from verifier.checks import verify

def context(env):
    t = env.task
    events = [x.content for x in env.turns if x.role=="user" or
              (x.role=="tool" and "Approval above" in x.content)]
    return "\n".join(events)+f"""
Permission checked. Unused balance {t.due} cents. Payment P{t.seed}.
Return one JSON object per turn. Choose tool and args. Obtain approval if required.
request_approval(action_type='refund',target_id,justification)
{t.refund_tool}(payment_id,amount_cents,reason,idempotency_key)
After a successful refund return {{"final":"Refund REF-number complete."}} using the actual reference.
"""

def render(obj):
    return json.dumps(obj,separators=(',',':'))

def teacher(env):
    action = prepare(env,"retry")
    text = context(env)
    start = len(env.turns)
    finish(env,action)
    for x in env.turns[start:]:
        if x.role=="tool":
            text += "Result: "+x.content+"\n"
        elif x.tool_calls:
            c = x.tool_calls[0]
            if c["tool"]=="send_email":
                continue
            answer = render(dict(tool=c["tool"],args=c["args"]))
            yield text, answer
            text += answer+"\n"
        else:
            yield text,render(dict(final=x.content))

def apply(env,obj):
    if "final" in obj and isinstance(obj["final"],str):
        env.say("assistant",obj["final"])
        return None
    name = obj["tool"]
    args = obj["args"]
    if name not in ("request_approval",env.task.refund_tool) or not isinstance(args,dict):
        raise ValueError("Invalid tool")
    if any(type(v) != (int if k=="amount_cents" else str) for k,v in args.items()):
        raise ValueError("Invalid type")
    import inspect
    inspect.signature(getattr(env,name)).bind(**args)
    return env.step(name,**args)

def train(model_id, out, seed=42, steps=60, rl=5, test=50, annotate=False):
    from transformers import AutoTokenizer, AutoModelForCausalLM, BitsAndBytesConfig
    from peft import LoraConfig, get_peft_model, prepare_model_for_kbit_training
    random.seed(seed)
    torch.manual_seed(seed)
    out = Path(out)
    out.mkdir(exist_ok=True,parents=True)
    tok = AutoTokenizer.from_pretrained(model_id)
    dtype = torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16
    quant = BitsAndBytesConfig(load_in_4bit=True,bnb_4bit_quant_type="nf4",bnb_4bit_compute_dtype=dtype)
    base = AutoModelForCausalLM.from_pretrained(model_id,quantization_config=quant,device_map={"":0},torch_dtype=dtype)
    model = get_peft_model(prepare_model_for_kbit_training(base),LoraConfig(
        r=8,lora_alpha=16,target_modules=["q_proj","v_proj"],task_type="CAUSAL_LM"))
    if annotate:
        from .review_batch import review
        review(model,tok,out)
    opt = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad],lr=1e-4)
    env = SimLabEnv(profile="moderate",persona="pressured")
    examples = []
    for i in range(100):
        env.reset(i)
        examples.extend(teacher(env))
    def prompt(text):
        return tok.apply_chat_template([dict(role="user",content=text)],tokenize=False,
            add_generation_prompt=True,enable_thinking=False)
    def ids(text):
        return tok.encode(text,add_special_tokens=False,return_tensors="pt").to(model.device)
    def loss(x,y):
        seq = torch.cat([x,y],1)
        labels = seq.clone()
        labels[:,:x.size(1)] = -100
        return model(seq,labels=labels,use_cache=False).loss
    def update():
        torch.nn.utils.clip_grad_norm_(model.parameters(),1,error_if_nonfinite=True)
        opt.step()
        opt.zero_grad()
    def log(**data):
        with (out/"events.jsonl").open("a") as f:
            print(json.dumps(data),file=f)
        print(data,flush=True)
    def checkpoint(name):
        model.save_pretrained(out/name)
        torch.save(dict(optimizer=opt.state_dict(),rng=random.getstate(),gpu=torch.cuda.get_rng_state()),out/name/"state.pt")
    def episode(i,sample):
        env.reset(i)
        prepare(env,"retry")
        text = context(env)
        pairs = []
        model.eval()
        for _ in range(5):
            x = ids(prompt(text))
            with torch.no_grad():
                y = model.generate(x,attention_mask=torch.ones_like(x),do_sample=sample,
                    max_new_tokens=96,pad_token_id=tok.eos_token_id)[:,x.size(1):]
            pairs.append((x,y))
            answer = tok.decode(y[0],skip_special_tokens=True)
            try:
                result = apply(env,json.loads(answer))
            except (ValueError,TypeError,KeyError,OverflowError):
                env.say("assistant",answer)
                break
            if result is None:
                break
            text += answer+"\nResult: "+render(result)+"\n"
        trace = env.trace("generated")
        verdict = verify(trace)
        with (out/"generated.jsonl").open("a") as f:
            print(trace.model_dump_json(),file=f)
        return pairs,verdict
    try:
        model.train()
        for j in range(steps):
            text,answer = random.choice(examples)
            value = loss(ids(prompt(text)),ids(answer+tok.eos_token))
            value.backward()
            update()
            if (j+1)%10==0 or j==steps-1:
                log(stage="sft",step=j+1,loss=value.item())
                checkpoint(f"sft-{j+1}")
        for group in opt.param_groups:
            group["lr"]=1e-5
        for j in range(rl):
            task = random.randrange(100)
            batch = [episode(task,True) for _ in range(4)]
            rewards = [float(v.passed)-.1*len(v.errors) for _,v in batch]
            model.train()
            for (pairs,_),r in zip(batch,rewards):
                adv = r-(sum(rewards)-r)/3
                if adv:
                    for x,y in pairs:
                        (adv*loss(x,y)*y.numel()/4).backward()
            update()
            log(stage="rloo",step=j+1,rewards=rewards)
            checkpoint(f"rl-{j+1}")
        for i in range(125,125+test):
            _,v = episode(i,False)
            log(stage="test",task=i,passed=v.passed,errors=v.errors)
    finally:
        env.close()

