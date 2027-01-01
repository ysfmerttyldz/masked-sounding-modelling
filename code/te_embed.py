# text embeddings with the authors' own scripts; only the place of the encoder is changed to our checked copy
import te_stub,sys,os,runpy; os.chdir("te_code/src"); sys.path.insert(0,"."); os.environ["HF_HUB_OFFLINE"]="1"
import sentence_transformers as s
import te_st; f=te_st.SentenceTransformer
s.SentenceTransformer=f; import scripts.build_modality_embeddings as m
which=sys.argv[1]; cfg="configs/bigbase5/v06_eval_local.yaml"; out="modality_catalog/cache/bigbase5-v05-no-prefix"; sys.argv=[which,"--config",cfg,"--encoder","embeddinggemma-2","--output-dir",out,"--device","cuda"]; runpy.run_module(f"scripts.{which}",run_name="__main__")
