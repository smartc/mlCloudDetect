"""Contact sheet of a random sample of auto-labelled frames, for spot checks.

usage: contact_sheet.py rows.json out.jpg N seed "python filter on r, e.g. r['label']=='Clear'"
Frames are read from $FRAMES_DIR (local copy of training_data/) or fetched with scp from
$FRAMES_REMOTE (e.g. host:mlCloudDetect/training_data).
"""
import json,random,sys,os,subprocess
from PIL import Image,ImageDraw
rows=json.load(open(sys.argv[1])); out=sys.argv[2]; n=int(sys.argv[3]); random.seed(int(sys.argv[4]))
sel=[r for r in rows if eval(sys.argv[5],{},{'r':r})]
print(len(sel),'match')
sel=random.sample(sel,min(n,len(sel)))
L=os.environ.get('FRAMES_DIR','training_data').rstrip('/')+'/'; REMOTE=os.environ.get('FRAMES_REMOTE',''); T=os.path.expanduser('~/.cache/mlclouddetect-thumbs/')
os.makedirs(T,exist_ok=True)
need=[r['file'] for r in sel if not os.path.exists(L+r['file']) and not os.path.exists(T+r['file'].replace('/','_'))]
for f in need:
    if not REMOTE: sys.exit(f'missing {L+f} and FRAMES_REMOTE not set')
    subprocess.run(['scp','-q',f'{REMOTE.rstrip("/")}/{f}',T+f.replace('/','_')],check=True)
S=320; cols=4; rws=(len(sel)+cols-1)//cols
m=Image.new('RGB',(cols*S,rws*S)); d=ImageDraw.Draw(m)
for i,r in enumerate(sel):
    p=L+r['file'] if os.path.exists(L+r['file']) else T+r['file'].replace('/','_')
    im=Image.open(p).convert('RGB'); im.thumbnail((S,S)); x,y=(i%cols)*S,(i//cols)*S; m.paste(im,(x,y))
    d.text((x+4,y+4),f"{i} {r['time'][:13]} s{r['stars_min']}-{r['stars_max']} x{r['x_min']}..{r['x_max']}",fill=(255,255,0))
m.save(out,quality=80)
for i,r in enumerate(sel): print(i,r['file'],r['label'])
