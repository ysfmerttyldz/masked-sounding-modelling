# text only version of the encoder (mean pooling, normalized), because the packaged loader needs an image package
import torch,numpy as np,transformers as tf
class Pooling:
    def get_config_dict(s): return {"embedding_dimension":768,"pooling_mode":"mean","include_prompt":True}
class SentenceTransformer:
    prompts={}; max_seq_length=8192
    def __init__(s,*a,**k):
        p="te_data/textmodel"; s.tokenizer=tf.AutoTokenizer.from_pretrained(p,local_files_only=True); c=tf.AutoConfig.from_pretrained(p,local_files_only=True); c.vision_config=None; c.audio_config=None
        s.m,i=tf.AutoModel.from_pretrained(p,config=c,dtype="auto",local_files_only=True,output_loading_info=True); print("encoder",type(s.m).__name__,next(s.m.parameters()).dtype,"missing",i["missing_keys"],"unexpected (text part)",[x for x in i["unexpected_keys"] if "vision" not in x and "audio" not in x][:5]); s.m=s.m.cuda().eval(); s.tokenizer.padding_side="right"
    def children(s): return [Pooling()]
    @torch.inference_mode()
    def encode(s,T,batch_size=32,**k):
        o=np.zeros((len(T),768),"f4"); L=np.argsort([len(t) for t in T])
        for a in range(0,len(T),batch_size):
            j=L[a:a+batch_size]; b=s.tokenizer([T[x] for x in j],padding=True,return_tensors="pt").to("cuda"); h=s.m(input_ids=b["input_ids"],attention_mask=b["attention_mask"]).last_hidden_state.float(); w=b["attention_mask"][...,None].float(); o[j]=torch.nn.functional.normalize((h*w).sum(1)/w.sum(1),dim=-1).cpu().numpy()
        return o
