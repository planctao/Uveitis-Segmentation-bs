import urllib.request,urllib.parse,json,concurrent.futures,time
from pathlib import Path
OUT=Path(__file__).parent
qs={
'cn_fa':'JOURNAL:"Zhonghua Yan Ke Za Zhi" AND (TITLE_ABS:"fluorescein angiography" OR TITLE_ABS:"ultra-widefield")',
'clinical_classics':'(TITLE:"new scoring system" AND TITLE_ABS:angiography) OR (TITLE_ABS:uveitis AND TITLE_ABS:"widefield" AND (AUTH_FIRST:Leder OR AUTH_FIRST:Pecen OR AUTH_FIRST:Campbell))',
'med_methods':'TITLE:"nnU-Net" OR TITLE:"Segment anything in medical images" OR TITLE:"Boundary loss for highly unbalanced segmentation" OR TITLE:"TransUNet" OR TITLE:"A foundation model for generalizable disease detection from retinal images"',
'uncertainty':'TITLE:"Uncertainty-aware Self-ensembling" OR TITLE:"A Probabilistic U-Net" OR TITLE:"Generalised Dice Overlap" OR TITLE:"The Focal Tversky loss"',
'fa_survey':'TITLE:"Detection and quantification of fluorescein angiography leakage" OR TITLE:"Quantitative imaging for assessing uveitis activity"',
}
def run(k,q):
 u='https://www.ebi.ac.uk/europepmc/webservices/rest/search?'+urllib.parse.urlencode({'query':q,'format':'json','pageSize':60,'resultType':'core'})
 for i in range(6):
  try:
   d=json.load(urllib.request.urlopen(u,timeout=35));(OUT/(k+'.json')).write_text(json.dumps(d,ensure_ascii=False,indent=2));return k,d.get('hitCount')
  except Exception as e:
   if i==5:return k,str(e)
   time.sleep(1)
with concurrent.futures.ThreadPoolExecutor(max_workers=4) as ex:
 for r in ex.map(lambda kv:run(*kv),qs.items()):print(r)
