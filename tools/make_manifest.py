import pandas as pd, sys
n=int(sys.argv[1]); out=sys.argv[2]
d=pd.read_csv('common_voice_subset/train.tsv',sep='\t',usecols=['path','sentence'],quoting=3)
d=d.dropna().sample(n=n,random_state=42).reset_index(drop=True)
pd.DataFrame({'sample_id':d.path.str.replace('.mp3',''),'ground_truth':d.sentence,'audio_path':'common_voice_subset/clips/'+d.path}).to_csv(out,index=False)
