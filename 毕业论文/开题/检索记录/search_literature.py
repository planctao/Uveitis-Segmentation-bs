import urllib.request, urllib.parse, json, concurrent.futures, re, time
from pathlib import Path
OUT=Path(__file__).resolve().parent
queries={
 'cn_uveitis':'JOURNAL:"Zhonghua Yan Ke Za Zhi" AND (TITLE_ABS:uveitis OR TITLE_ABS:Behcet)',
 'cn_fa':'JOURNAL:"Zhonghua Yan Ke Za Zhi" AND (TITLE_ABS:"fluorescein angiography" OR TITLE_ABS:"ultra-widefield")',
 'cn_ai':'JOURNAL:"Zhonghua Yan Ke Za Zhi" AND (TITLE_ABS:"artificial intelligence" OR TITLE_ABS:"deep learning")',
 'fa_ai':'(TITLE_ABS:"fluorescein angiography") AND (TITLE_ABS:leakage) AND (TITLE_ABS:segmentation OR TITLE_ABS:"deep learning" OR TITLE_ABS:automated)',
 'fa_clinical':'(TITLE_ABS:uveitis) AND (TITLE_ABS:"ultra-widefield" OR TITLE_ABS:"wide-field") AND (TITLE_ABS:"fluorescein")',
 'fa_grading':'(TITLE_ABS:"fluorescein angiography") AND (TITLE_ABS:"interobserver" OR TITLE_ABS:"inter-observer" OR TITLE_ABS:"agreement" OR TITLE_ABS:"scoring") AND (TITLE_ABS:uveitis OR TITLE_ABS:leakage)',
 'retfound':'TITLE_ABS:RETFound OR TITLE:"foundation model for generalizable disease detection"',
 'sam_med':'TITLE:"Segment anything in medical images" OR TITLE_ABS:"fluorescein angiography" AND TITLE_ABS:"segment anything"',
 'clinical_consensus':'TITLE:"Standardization of uveitis nomenclature" OR TITLE:"A new scoring system for fluorescein angiography" OR TITLE:"Standardization of uveitis imaging"',
 'retinal_foundation':'(TITLE:retinal OR TITLE:ophthalmic OR TITLE:ophthalmology) AND TITLE:"foundation model"',
 'fa_reliability':'TITLE_ABS:leakage AND (TITLE_ABS:Dice OR TITLE_ABS:annotator OR TITLE_ABS:observer) AND TITLE_ABS:uveitis',
 'seg_methods':'TITLE:"nnU-Net" OR TITLE:"Boundary loss for highly unbalanced segmentation" OR TITLE:"Generalised Dice overlap" OR TITLE:"A Probabilistic U-Net" OR TITLE:"Learning probabilistic segmentation"',
}
def fetch(k,q):
 u='https://www.ebi.ac.uk/europepmc/webservices/rest/search?'+urllib.parse.urlencode({'query':q,'format':'json','pageSize':50,'resultType':'core'})
 try:
  
  for attempt in range(5):
   try:
    data=json.load(urllib.request.urlopen(u,timeout=35)); break
   except Exception:
    if attempt==4: raise
    time.sleep(1)
  (OUT/(k+'.json')).write_text(json.dumps(data,ensure_ascii=False,indent=2))
  return k, data.get('hitCount'),[{x:r.get(x) for x in ['title','authorString','pubYear','doi','id','journalTitle']}|{'journal':r.get('journalInfo',{}).get('journal',{}).get('title')} for r in data.get('resultList',{}).get('result',[])][:35]
 except Exception as e:return k,str(e)
with concurrent.futures.ThreadPoolExecutor(max_workers=5) as ex:
 for result in ex.map(lambda kv:fetch(*kv),queries.items()): print(json.dumps(result,ensure_ascii=False))
