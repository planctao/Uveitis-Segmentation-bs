import urllib.request,urllib.parse,json,time,concurrent.futures
from pathlib import Path
D=Path(__file__).parent
jobs=[]
for key,q in {
 'scoring':'AUTH_LAST:Tugal-Tutkun AND FIRST_PDATE:[2009-01-01 TO 2011-12-31] AND TITLE_ABS:scoring',
 'leder':'AUTH_LAST:Leder AND TITLE_ABS:uveitis AND TITLE_ABS:angiography',
 'nnunet':'DOI:10.1038/s41592-020-01008-z',
 'transunet':'TITLE:TransUNet AND JOURNAL:"Medical Image Analysis"',
 'boundary':'TITLE:"Boundary loss" AND JOURNAL:"Medical Image Analysis"',
 'metrics':'DOI:10.1038/s41592-023-02150-0 OR DOI:10.1038/s41592-023-02151-z',
}.items():
 jobs.append((key,'https://www.ebi.ac.uk/europepmc/webservices/rest/search?'+urllib.parse.urlencode({'query':q,'format':'json','pageSize':20,'resultType':'core'}),'json'))
for k,t in {
 'unet':'U-Net Convolutional Networks for Biomedical Image Segmentation',
 'fpn':'Feature Pyramid Networks for Object Detection',
 'convnext':'A ConvNet for the 2020s',
 'swin':'Swin Transformer Hierarchical Vision Transformer using Shifted Windows',
 'swinunet':'Swin-Unet Unet-Like Pure Transformer for Medical Image Segmentation',
 'dino':'Emerging Properties in Self-Supervised Vision Transformers',
 'dinov2':'DINOv2 Learning Robust Visual Features without Supervision',
 'mae':'Masked Autoencoders Are Scalable Vision Learners',
 'sam':'Segment Anything',
 'sam2':'SAM 2 Segment Anything in Images and Videos',
 'uamt':'Uncertainty-aware Self-ensembling Model for Semi-supervised 3D Left Atrium Segmentation',
 'probunet':'A Probabilistic U-Net for Segmentation of Ambiguous Images',
 'focaltversky':'The Focal Tversky Loss Function for Medical Image Segmentation',
 'peronamalik':'Scale-space and edge detection using anisotropic diffusion',
}.items():jobs.append(('crossref_'+k,'https://api.crossref.org/works?'+urllib.parse.urlencode({'query.title':t,'rows':2}),'json'))
ids='41073321,37550968,37408422,38583060,33342114,32187951,37550977,27998457,38955758,26693770,34098697,37012586,38825947,38955757,39375137,38462374'
jobs.append(('chinese_originals','https://eutils.ncbi.nlm.nih.gov/entrez/eutils/efetch.fcgi?db=pubmed&id='+ids+'&retmode=xml','xml'))
for doi in ['10.11834/jig.200704','10.11834/jig.20080102']:
 jobs.append((doi.split('/')[-1],'https://www.cjig.cn/zh/article/doi/'+doi+'/','html'))
def run(job):
 k,u,ext=job
 for i in range(5):
  try:
   b=urllib.request.urlopen(urllib.request.Request(u,headers={'User-Agent':'Academic-literature-review/1.0'}),timeout=35).read();(D/(k+'.'+ext)).write_bytes(b)
   if ext=='json':
    d=json.loads(b)
    if k.startswith('crossref'):
     return k,[{x:r.get(x) for x in ['title','DOI','container-title','published','event','author']} for r in d['message']['items']]
    return k,[(r['id'],r['title'],r.get('doi')) for r in d.get('resultList',{}).get('result',[])]
   return k,len(b)
  except Exception as e:
   if i==4:return k,str(e)
   time.sleep(1)
with concurrent.futures.ThreadPoolExecutor(max_workers=6) as ex:
 for r in ex.map(run,jobs):print(json.dumps(r,ensure_ascii=False))
