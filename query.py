from llama_cpp import Llama


model_name = "rbio-tf"
qtype = "fp16"
qtype = "Q4_K_M"



llm = Llama(
    model_path= f"/Users/alexanderfarnum/Documents/data/gguf/{model_name}.{qtype}.gguf",
    n_ctx=4096,
    n_threads=8,        # match your CPU cores
    n_batch=512,
    verbose=False,
)


system_prompt = """A conversation between a User and a Biologist. The user asks a question, 
                  and the Biologist solves it. The biologist first thinks about the reasoning process in the mind and 
                  then provides the user with the answer. The reasoning process and answer are enclosed within 
                  <think> </think> and <answer> </answer> tags, respectively, i.e., <think> reasoning process here </think> <answer> answer here </answer>. 
                  The Biologist will evaluate each step of this problem, using logical reasoning and evidence from the prompt."""

user_prompt = "Is a knockdown of RNPS1 in rpe1 cells likely to result in differential expression of SPARC? The answer is either yes or no."

full_prompt = f"<|system|>\n{system_prompt}\n<|user|>\n{user_prompt}\n<|assistant|>\n"

output = llm(
    full_prompt,
    max_tokens=256,
    temperature=0.7,
    stop=["<|system|>", "<|user|>"]
)

print(output["choices"][0]["text"])


output = llm(
    user_prompt,
    max_tokens=256,
    temperature=0.7,
    top_p=0.95,
    stop=["</s>"],
)

print(output["choices"][0]["text"])
