"""Reproducible AG News topic classification and retrieval benchmark."""
import json, re, csv, hashlib, argparse, urllib.request
from pathlib import Path
import numpy as np
import pandas as pd
import onnxruntime as ort
from tokenizers import Tokenizer
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.decomposition import TruncatedSVD
from sklearn.preprocessing import normalize
from sklearn.metrics import accuracy_score, f1_score, classification_report, confusion_matrix
from sklearn.model_selection import train_test_split
ROOT=Path(__file__).resolve().parent
LABELS=['World','Sports','Business','Sci/Tech']
DATA_BASE='https://raw.githubusercontent.com/mhjabreel/CharCnn_Keras/master/data/ag_news_csv/'
MODEL_BASE='https://huggingface.co/Xenova/all-MiniLM-L6-v2/resolve/main/'
SEED=42
def download(url,p):
    p.parent.mkdir(parents=True,exist_ok=True)
    if not p.exists(): urllib.request.urlretrieve(url,p)
def sample(p,n):
    df=pd.read_csv(p,header=None,names=['label','title','description'])
    df['title']=df.title.fillna('').astype(str)
    df['text']=df.title+' '+df.description.fillna('').astype(str)
    df=df.drop_duplicates('text')
    a,_=train_test_split(df,train_size=n,stratify=df.label,random_state=SEED)
    return a.reset_index(drop=True)
def tokens(text): return re.findall(r'[a-z0-9]{2,}',text.lower())
def embed(texts,model_dir):
    tok=Tokenizer.from_file(str(model_dir/'tokenizer.json'))
    tok.enable_truncation(max_length=96); tok.enable_padding()
    opt=ort.SessionOptions(); opt.intra_op_num_threads=4; opt.inter_op_num_threads=1
    session=ort.InferenceSession(str(model_dir/'model.onnx'),sess_options=opt,providers=['CPUExecutionProvider'])
    out=[]
    inputs={i.name for i in session.get_inputs()}
    for i in range(0,len(texts),32):
        rows=tok.encode_batch(list(texts[i:i+32]))
        mask=np.array([x.attention_mask for x in rows],dtype=np.int64)
        feed={'input_ids':np.array([x.ids for x in rows],dtype=np.int64),'attention_mask':mask,'token_type_ids':np.array([x.type_ids for x in rows],dtype=np.int64)}
        result=session.run(None,{k:v for k,v in feed.items() if k in inputs})[0]
        pooled=(result*mask[:,:,None]).sum(1)/mask.sum(1)[:,None]
        out.append(normalize(pooled))
        if i%320==0: print('Embedded',i,'/',len(texts),flush=True)
    return np.vstack(out)
def report(model,x,y):
    pred=model.predict(x)
    return {'accuracy':float(accuracy_score(y,pred)),'macro_f1':float(f1_score(y,pred,average='macro')),'matrix':confusion_matrix(y,pred,labels=range(4)).tolist(),'per_class':classification_report(y,pred,labels=range(4),target_names=LABELS,output_dict=True,zero_division=0)}
def arr(x,decimals=6): return np.round(x,decimals).tolist()
def main():
    ap=argparse.ArgumentParser(); ap.add_argument('--cache',type=Path,default=ROOT/'cache'); ap.add_argument('--train',type=int,default=2400); ap.add_argument('--test',type=int,default=600); a=ap.parse_args()
    cache=a.cache; md=cache/'minilm'; train=cache/'ag_train.csv'; test=cache/'ag_test.csv'
    download(DATA_BASE+'train.csv',train); download(DATA_BASE+'test.csv',test)
    download(MODEL_BASE+'onnx/model_quantized.onnx',md/'model.onnx'); download(MODEL_BASE+'tokenizer.json',md/'tokenizer.json')
    tr=sample(train,a.train); te=sample(test,a.test)
    te=te.loc[~te.text.isin(set(tr.text))].reset_index(drop=True)
    y=tr.label.to_numpy()-1; yt=te.label.to_numpy()-1
    # Custom tokenizer ensures Python and JS share Unicode-independent tokenization.
    v=TfidfVectorizer(tokenizer=tokens,token_pattern=None,lowercase=False,max_features=4500,min_df=2,sublinear_tf=True)
    x=v.fit_transform(tr.text); xt=v.transform(te.text)
    lr=LogisticRegression(max_iter=700,random_state=SEED).fit(x,y)
    svd=TruncatedSVD(n_components=64,random_state=SEED).fit(x)
    z=normalize(svd.transform(x)); zt=normalize(svd.transform(xt))
    lsa=LogisticRegression(max_iter=700,random_state=SEED).fit(z,y)
    # Headline-only index reduces redistribution of source text.
    idx=tr.groupby('label',group_keys=False).sample(n=50,random_state=SEED).reset_index(drop=True)
    ix=v.transform(idx.title); iz=normalize(svd.transform(ix))
    texts=list(tr.text)+list(te.text)+list(idx.title)
    em=embed(texts,md); en,et,ei=np.split(em,[len(tr),len(tr)+len(te)])
    tlr=LogisticRegression(max_iter=700,random_state=SEED).fit(en,y)
    def retrieval(q,index):
        sim=q@index.T; sim=np.asarray(sim.toarray() if hasattr(sim,'toarray') else sim)
        order=np.argsort(-sim,axis=1,kind='stable')[:,:5]
        rel=(idx.label.to_numpy()[order]-1)==yt[:,None]
        return {'p_at_5':float(rel.mean()),'hit_at_5':float(rel.any(1).mean()),'mrr_at_5':float(np.mean([1/(np.argmax(row)+1) if row.any() else 0 for row in rel]))}
    scores={'TF-IDF + LR':report(lr,xt,yt),'LSA + LR':report(lsa,zt,yt),'MiniLM + LR':report(tlr,et,yt)}
    rank={'TF-IDF':retrieval(xt,ix),'LSA':retrieval(zt,iz),'MiniLM':retrieval(et,ei)}
    out={'labels':LABELS,'train':len(tr),'test':len(te),'index':len(idx),'scores':scores,'retrieval':rank,'seed':SEED,'source_sha256':{p.name:hashlib.sha256(p.read_bytes()).hexdigest() for p in [train,test,md/'model.onnx',md/'tokenizer.json']},
    'vocab':v.get_feature_names_out().tolist(),'idf':arr(v.idf_),'coef':arr(lr.coef_),'intercept':arr(lr.intercept_),'components':arr(svd.components_.T,5),'lsa_coef':arr(lsa.coef_),'lsa_intercept':arr(lsa.intercept_),'mini_coef':arr(tlr.coef_),'mini_intercept':arr(tlr.intercept_),'docs': [{'title':r.title,'label':int(r.label-1),'lsa':arr(iz[i],5),'mini':arr(ei[i],5),'sparse':[[int(j),float(round(f,6))] for j,f in zip(ix[i].indices,ix[i].data)]} for i,r in idx.iterrows()]}
    (ROOT/'results').mkdir(exist_ok=True); (ROOT/'results'/'benchmark.json').write_text(json.dumps({k:out[k] for k in ['labels','train','test','index','scores','retrieval','seed','source_sha256']},indent=2))
    (ROOT/'results'/'dashboard_data.json').write_text(json.dumps(out,separators=(',',':'),ensure_ascii=False))
    print(json.dumps({k:out[k] for k in ['train','test','scores','retrieval']},indent=2))
if __name__=='__main__': main()
