# 3. From text continuer to assistant

After pre-training, Kiln continues text: give it "The capital of France is" and
it writes on. It has never seen a conversation. Chat tuning (`sft.py`) shows it
about 200,000 of them in the chat format:

```
<|bos|><|user_start|>Why is the sky blue?<|user_end|><|assistant_start|>Sunlight is ... <|assistant_end|>
```

The loss is counted only on the assistant's words and its end marker, so the
model learns to answer, not to imitate users. The data is smol-smoltalk
(HuggingFace, Apache 2.0), conversations written for small models, plus 600
short conversations from `kiln/identity.py` so it knows what it is: without
them a model trained on web text claims to be ChatGPT.

Conversations are packed into rows of 1,024 tokens. Learning rates are 10% of
pre-training and fall linearly to zero; one pass over the data. 2% of the rows
are held out to watch for over-fitting.
