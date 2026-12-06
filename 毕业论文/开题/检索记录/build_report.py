from pathlib import Path
import json,re,csv,html,xml.etree.ElementTree as ET
D=Path(__file__).resolve().parent
OUT=D.parent
records={}
for p in D.glob('*.json'):
 try:
  for r in json.loads(p.read_text()).get('resultList',{}).get('result',[]):records[r['id']]=r
 except (ValueError,AttributeError):pass
papers=[]
def ep(code,pmid,cn,section,priority,scope,summary,use,limit):
 r=records[pmid];j=r.get('journalInfo',{});authors=r.get('authorList',{}).get('author',[])
 p=dict(code=code,title=r['title'].strip('[] .'),chinese=cn,authors=r.get('authorString',''),year=r['pubYear'],venue='中华眼科杂志' if code.startswith('C') else j.get('journal',{}).get('title',''),doi=r.get('doi',''),url='https://pubmed.ncbi.nlm.nih.gov/'+pmid+'/',source='https://www.ebi.ac.uk/europepmc/webservices/rest/search?query=EXT_ID:'+pmid+'&format=json&resultType=core',section=section,priority=priority,scope=scope,summary=summary,use=use,limit=limit,volume=j.get('volume',''),issue=j.get('issue',''),pages=r.get('pageInfo',''),abstract=r.get('abstractText',''),verification='题录及摘要' if r.get('abstractText') else '题录；无公开摘要',kind='journal',country='中国期刊' if code.startswith('C') else '国外期刊/会议')
 if pmid in ['35877095','41858681']:p['verification']='题录、摘要及开放全文关键段落'
 papers.append(p)
def cj(code,slug,section,priority,summary,use,limit):
 s=(D/(slug+'.html')).read_text()
 def m(k):
  v=re.findall('name="'+re.escape(k)+'" content="([^"]*)',s);return html.unescape(v[0]) if v else ''
 papers.append(dict(code=code,title=m('citation_title'),chinese=m('citation_title'),authors=m('dcterms.creator'),year=m('citation_year'),venue='中国图象图形学报',doi=m('citation_doi'),url=m('citation_public_url'),source=m('citation_public_url'),section=section,priority=priority,scope='通用医学分割/基础方法',summary=summary,use=use,limit=limit,volume=m('citation_volume'),issue=m('citation_issue'),pages=m('citation_firstpage')+'-'+m('citation_lastpage'),abstract=m('description'),verification='期刊官网题录及摘要',kind='journal',country='中国期刊'))
# 中国期刊：按发表来源而非作者国籍计数；中文医学题名保留可核验的英文索引并附中文释义。
ep('C01','41073321','中国葡萄膜炎诊断要点专家共识（2025）','一','必读','葡萄膜炎临床',
'系统梳理葡萄膜炎诊断要点，强调疾病病因、解剖部位及临床表现的复杂性，是界定研究对象的国内临床依据。',
'用于介绍疾病和诊断背景，明确算法只辅助影像量化，不能替代完整临床诊断。','专家共识，不提供分割算法或像素级性能基准。')
ep('C02','37550968','中国白塞病性葡萄膜炎临床诊疗专家共识（2023）','一','推荐','葡萄膜炎临床',
'介绍白塞病性葡萄膜炎的诊断和治疗，指出视网膜血管闭塞、视网膜及视神经萎缩等致盲风险。',
'用于说明炎症相关血管病变的临床意义，支持定量监测需求。','仅代表特定葡萄膜炎亚型，不能外推全部病例。')
ep('C03','37408422','中国Vogt-Koyanagi-Harada综合征临床诊疗专家共识（2023）','一','选读','葡萄膜炎临床',
'总结VKH综合征不同阶段的临床表现与诊疗意见，体现葡萄膜炎不同亚型和阶段的影像异质性。',
'用于解释疾病亚型差异，提醒数据集应记录诊断和阶段。','与单纯视网膜血管渗漏的联系间接，不宜作为核心算法依据。')
ep('C04','38583060','基于文献数据挖掘的中国葡萄膜炎研究现状分析','一、五','推荐','国内研究格局',
'对2013—2022年英文文献进行计量与主题建模，分析中国葡萄膜炎研究的规模、合作及优势方向。',
'用于国内研究现状开头，说明既有研究重心及跨学科研究空间。','检索时段较早，不能据此断言2026年某算法方向尚无人研究。')
ep('C05','33342114','中国葡萄膜炎亚专科70年进展回顾','一','选读','国内临床发展',
'回顾国内葡萄膜炎临床与基础研究的发展及防治挑战，为研究背景提供历史脉络。',
'用于背景部分的国内进展概述，与近期共识配合引用。','历史综述，不作为最新算法性能证据。')
ep('C06','32187951','白塞病性葡萄膜炎患者的临床特征','一','推荐','临床原始研究',
'回顾132例患者、233眼的临床表现、并发症和治疗，提示黄斑水肿等并发症及视功能损害值得关注。',
'用于解释为何既要监测血管炎症，也要关注黄斑区域病变。','临床回顾研究，不能将病灶发生比例直接套用于本项目。')
ep('C07','37550977','OCT及OCTA在非感染性葡萄膜炎中的研究进展','一、二','推荐','邻近影像模态',
'综述OCT、SS-OCT与OCTA对非感染性葡萄膜炎中视网膜、脉络膜及并发症的评估作用。',
'用于交代多模态影像背景，并区分结构、血流和荧光渗漏信息。','OCTA不是FA；其血流可视化结果不能替代动态外渗观察。')
ep('C08','27998457','超广角血管造影在后葡萄膜炎及全葡萄膜炎评估与管理中的应用','二','必读','葡萄膜炎FA/UWFA直接证据',
'比较42例、82眼的常规与超广角造影；超广角发现更多周边活动性炎症，并影响部分患者的治疗策略。',
'用于说明视野影响病灶检出，支持常规FA与UWFA应分层讨论。','病例量有限；临床检出差异不能直接等同算法分割增益。')
ep('C09','38955758','超广角OCTA能否替代传统眼底血管造影','二','必读','成像机制与适应证',
'讨论OCTA的快速、无创优势及动态血管功能评估的局限，认为现阶段尚不能全面替代传统造影。',
'用于解释为什么在OCTA快速发展的背景下仍研究FA渗漏。','观点与进展讨论，不是设备泛化的算法对照试验。')
ep('C10','26693770','前葡萄膜炎患者周边视网膜改变的临床观察','二','推荐','葡萄膜炎UWFA直接证据',
'利用超广角FA观察20例、33眼，发现部分前葡萄膜炎眼存在周边血管渗漏，包括临床静止期眼。',
'用于说明临床表型与周边影像改变未必一致，强调全视野分析。','单中心小样本；题录未提供DOI，使用PubMed稳定链接。')
ep('C11','34098697','基于影像的人工智能在眼科中的应用','三','推荐','眼科AI综述',
'概述深度学习在眼科影像任务中的应用、不足及发展方向，提供从临床影像到算法的中文入口。',
'用于由人工判读过渡到自动分析，并引入分割任务。','综述年代早于当前基础模型，应与RETFound等原始论文配合。')
ep('C12','37012586','眼科人工智能研究发展的挑战与对策','三、五','推荐','眼科AI方法与转化',
'讨论标准数据集、算法创新、跨模态融合及临床可解释性不足等问题。',
'用于现有不足与研究设计，支撑规范数据划分及可解释结构先验。','不能把评论中的研究建议视为已验证的改进效果。')
ep('C13','38825947','人工智能用于眼病筛查与诊断的挑战和前景','三、五','选读','眼科AI与大模型',
'结合医学AI及大模型进展，讨论眼科应用机遇、限制和研究方向。',
'用于从传统任务专用模型过渡到基础模型。','筛查、诊断与像素级FA分割不同，不提供直接分割证据。')
ep('C14','38955757','人工智能在眼底病全流程管理中的创新与挑战','五','推荐','眼底AI临床转化',
'梳理AI用于眼底病筛查、诊断、治疗和预后的潜力，强调数据质量、解释性及跨场景泛化障碍。',
'用于论证从Dice改进到病灶量化和随访应用仍有距离。','覆盖多种眼底疾病；主要借鉴评价框架。')
ep('C15','42103665','眼科生成式人工智能大模型规范化应用中国专家共识（2026）','三、五','推荐','眼科大模型应用规范',
'结合GRADE、良好实践声明及Delphi方法，讨论眼科生成式大模型应用的技术、伦理和法律规范。',
'用于基础模型应用背景和临床转化局限，补充近期国内共识。','生成式大模型不等同于DINO等视觉表征模型；本共识不能证明FA分割有效性。')
ep('C16','38462374','基于深度学习的豹纹状眼底自动量化与分级初步研究','五','选读','邻近眼底定量任务',
'将眼底分割、区域定位与临床量化结合，分析病变密度和眼部参数之间的联系。',
'用于借鉴“分割→区域指标→临床关联”的研究路径。','彩色眼底、非葡萄膜炎，不能作为FA渗漏的性能对照。')
cj('C17','jig.200255','三','推荐','综述深度学习在重建、检测、分割、配准及辅助诊断中的应用，指出医学影像的小样本与复杂性问题。','用于概括医学影像AI的发展及有限标注的共同挑战。','影像模态广泛，基础模型相关结论需补充近期原始研究。')
cj('C18','jig.200704','三','推荐','从结构、跳跃连接、采样、残差、密集连接和注意力等角度梳理U-Net及其改进。','用于说明U-Net基线及常见结构改进，为后续Transformer路线铺垫。','综述不能替代U-Net原始论文；缺乏FA特定验证。')
cj('C19','jig.240467','三','必读','系统梳理CNN、视觉Transformer和视觉Mamba三类医学分割架构及其优势、局限与挑战。','作为近期中文方法综述入口，补齐CNN之后的技术脉络。','Mamba在综述中受关注不意味着一定适合当前小样本FA数据。')
cj('C20','jig.20080102','二、四','选读','回顾水平集在图像分割与曲线演化中的发展，解释处理轮廓拓扑变化的基本思想。','用于传统分割和边界演化的简短介绍，衔接项目的扩散/轮廓探索。','经典方法文献，年代较早；不作为新近研究代表。')
# 国外期刊与会议：临床证据优先。
ep('F01','16196117','葡萄膜炎命名标准化：首次国际研讨会结果','一','必读','临床标准',
'建立葡萄膜炎临床数据报告的通用命名和分级框架，是研究对象与临床指标规范化的重要来源。','用于界定疾病和临床活动性术语，与国内共识对应。','不是FA渗漏像素标注标准，需另列本课题标注规范。')
ep('F02','31047575','葡萄膜炎患者超广角FA的周边发现与视网膜血管渗漏','一、二','必读','葡萄膜炎UWFA直接证据',
'研究UWFA中的周边病变与血管渗漏，提供将周边炎症纳入评估的临床依据。','用于临床需求及常规视野遗漏周边信息的讨论。','影像发现与治疗决策研究，不是自动分割模型。')
ep('F03','38472380','前葡萄膜炎患者超广角FA特征','二','推荐','葡萄膜炎UWFA直接证据',
'在63例、93眼中评估UWFA，发现部分患者有视网膜血管渗漏，影响诊断和治疗；分级者κ为0.85—0.87。','用于说明UWFA的临床价值，也作为一致性并非普遍低的反例。','κ描述分级一致性，不能换算成边界Dice。')
ep('F04','27230121','白塞视网膜血管炎UWFA评分的观察者间变异','二、四','必读','标注/评分一致性',
'由三名评分者比较21例患者标准FA与UWFA评分，采用ICC等统计量评价一致性。','用于说明一致性取决于任务和评分标准，建立讨论主观性的临床背景。','这是评分研究，不是像素级分割；不能写作“医生间Dice”。')
ep('F05','37229721','视网膜血管炎严重程度分级的观察者内与观察者间可靠性','二、四','必读','标注/评分一致性',
'四位评分者评价50例患者；渗漏的观察者间ICC为0.66，观察者内ICC为0.85。','用于引出专家间差异与一致性评估，并强调重复标注和共识流程。','0.66是ICC而非Dice，且论文认为该分级具有良好可靠性。')
ep('F06','35877095','FA血管渗漏自动检测：概念验证','二、四','必读','葡萄膜炎FA分割直接证据',
'使用改进U-Net分割葡萄膜炎FA渗漏，独立50图测试DSC为0.563；全文报告两名标注者平均DSC为0.483（95%CI 0.439—0.528）。','用于自动分割现状、单帧局限及模糊边界/标注不确定性的直接依据。','标注一致性结果来自特定样本和流程，不能当作所有数据集的人类上限。')
ep('F07','32009203','用于视网膜血管炎评估的广角造影渗漏自动测量','二','推荐','FA量化综述',
'回顾FA渗漏自动分析在后部葡萄膜炎评估中的应用，强调可量化、可随访的临床终点。','用于串联传统人工观察、自动面积测量与临床量化。','这是综述而非新的分割算法，不应重复计为原始模型证据。')
ep('F08','38261457','使用深度学习分割视网膜血管炎的血管渗漏和闭塞','二、三','必读','视网膜血管炎FA分割直接证据',
'在82例患者463幅FA上比较U-Net、UNet++和DeepLabV3+等模型，渗漏及闭塞最佳Dice分别为0.6279和0.6992。','用于临床相关算法对照与CNN技术演进。','任务是渗漏/闭塞，不能与本项目两类可重叠病灶直接视为同一标签定义。')
ep('F09','41858681','儿童葡萄膜炎FA渗漏深度学习量化及临床参数关联','二、五','必读','高度相关的葡萄膜炎双渗漏分割',
'区分视网膜血管渗漏和黄斑渗漏，采用患者级五折及外部验证；内部两类Dice为0.7241/0.7273。全文报告重复标注子集的标注者间平均Dice约0.771。','作为最重要的近期临床对照，讨论类别定义、ITK-SNAP标注、视野差异、临床关联与患者级划分。','不能仅用相近标签推定与项目数据同源；需核对来源、重复患者和标注版本。其外部验证主要是多中心同型号设备。')
ep('F10','41123627','葡萄膜炎介质混浊与视网膜血管渗漏的深度学习评估','二、五','必读','葡萄膜炎FA直接证据',
'使用彩照评估介质混浊，并以LadderNet分割血管和渗漏；研究渗漏指标与炎症因素和治疗随访的关系。','用于说明成像质量、血管与渗漏区分及临床关联分析。','摘要中的较高Dice来自其特定数据与流程，不能跨研究直接排名。')
ep('F11','41873903','协同多尺度和小波融合的UWFA渗漏区域语义分割','二、三、四','必读','其他疾病FA渗漏分割',
'针对糖尿病视网膜病变UWFA，结合多尺度采样、小波变换、EMA与邻域细化，以兼顾全局局部信息和边界。','用于直接论证高分辨率FA的多尺度融合与边界细化需求。','疾病为DR而非葡萄膜炎；小波和多模块并不保证在本项目中有效。')
ep('F12','28432113','UWFA血管渗漏与微动脉瘤的自动定量表征','二','推荐','其他疾病UWFA定量',
'在原始与去畸变UWFA中自动分析渗漏和微动脉瘤，并与人工结果比较。','用于视野、投影畸变、面积归一化及临床量化的讨论。','报告的ICC为定量结果一致性，不能当成区域重叠Dice。')
ep('F13','31320384','UWFA自动渗漏量化与微动脉瘤识别的重复性','二、五','推荐','重复性与动态成像',
'比较同一造影中相同阶段成对图像的自动量化结果，评估血管、微动脉瘤和渗漏参数的稳定性。','用于说明时相选择、重复性和纵向随访需单独验证。','同次造影重复性不能替代跨设备、跨中心或跨时间泛化。')
ep('F14','25634978','糖尿病黄斑水肿FA渗漏的全自动分割','二','推荐','传统动态FA分割',
'在24眼中进行早晚期非刚性配准、差分、血管处理和活动轮廓分割，并评估与专家结果的一致性。','作为传统方法代表，说明利用时间变化鉴别渗漏的价值。','原文0.83等指标是accuracy，不是医生间Dice；疾病和ROI均有特定限制。')
ep('F15','35262648','弱监督深度学习的FA渗漏检测','二、三','推荐','有限标注与FA渗漏',
'利用残差注意力、类激活图和异常掩码损失减少对像素级训练标注的依赖，在多个FA数据集上验证。','用于标注成本问题及弱监督替代路线。','多个数据集含其他疾病，训练监督级别和测试标签需逐项比较。')
ep('F16','35778604','nAMD中黄斑新生血管与FA渗漏的深度学习分割','二','推荐','其他疾病FA渗漏分割',
'利用两组多中心试验FA数据分割新生血管病灶和渗漏，报告渗漏F1约0.65，并进行了专家临床可用性评价。','用于说明病灶边界难度及算法评价应结合临床专家判断。','nAMD病灶机制不同；F1与Dice的等价需限定同一二值定义和聚合口径。')
ep('F17','40902824','FA渗漏检测与量化：从人工评分到机器学习','二、五','必读','FA渗漏专门综述',
'系统梳理人工、半自动和AI渗漏量化的发展，讨论可重复指标、疾病严重度和疗效监测。','作为FA综述导航，帮助组织传统方法→深度学习→临床量化的叙述。','不把综述中的全部结论直接视作葡萄膜炎专属证据，应回溯原始研究。')
ep('F18','42082325','眼科FA报告专家共识：Delphi研究','二','必读','成像术语标准',
'通过25位视网膜专家的Delphi流程统一FA适应证和七类术语，包括窗样缺损、积存、渗漏及着色。','用于建立leakage、staining、window defect的规范表述和标注鉴别依据。','术语共识不自动解决单帧图像歧义，仍需时序和临床信息。')
ep('F19','37704728','RETFound：可泛化的视网膜疾病检测基础模型','三','必读','眼科自监督基础模型',
'通过160万幅未标注视网膜图像自监督预训练，在多种眼病与系统性疾病预测中展示标签效率和迁移能力。','用于自然引出眼科基础模型和少标注学习，并与自然图像DINO预训练比较。','原始任务以疾病检测/预测为主，不是FA渗漏分割；彩照/OCT预训练不能保证FA优势。')
ep('F20','40715051','RETFound-Green：以更少数据和计算训练视网膜基础模型','三','推荐','眼科高效基础模型',
'采用Token Reconstruction目标，在更少的公开眼底数据和计算预算下训练，并评估不同地区的下游任务。','用于说明基础模型比较应关注预训练目标、资源效率和外部泛化。','成本改进来自特定实验设定；没有直接证明FA分割更好。')
ep('F21','38253604','MedSAM：医学图像中的Segment Anything','三','必读','医学可提示基础模型',
'将SAM适配至多种医学影像分割任务，展示大规模医学数据和提示式分割的价值。','用于区分通用SAM、医学适配与眼科专用预训练，并讨论交互标注。','通常涉及提示；若与全自动模型比较，需说明提示来源，避免使用测试GT生成不现实的框。')
ep('F22','33288961','nnU-Net：自配置医学图像分割方法','三、五','必读','医学分割强基线',
'强调预处理、网络、训练和后处理的系统配置，证明可靠流程可以形成强医学分割基线。','用于解释公平对照应先控制数据处理、训练预算和评价设置。','不应将未经完整调优的U-Net代表整个CNN方法上限。')
ep('F23','39096845','TransUNet：从Transformer角度重思U-Net设计','三','必读','CNN/Transformer混合架构',
'将卷积局部特征与Transformer全局关系结合，提供混合架构医学分割路线。','用于补齐CNN之后的方法发展，并比较局部细节与全局语义。','此处引用2024年Medical Image Analysis正式发表版本，避免仅引用2021年预印本。')
ep('F24','33080507','高度不平衡分割的Boundary loss','四','必读','边界监督与类别不平衡',
'将区域边界距离信息引入损失，作为区域损失的补充，研究极不平衡分割。','用于解释区域重叠监督为何可能不足，衔接VS-UBR的边界优化动机。','几何边界损失与图像梯度约束不同，不能把所有边缘损失混称一种方法。')
# 会议等来源用已核验的Crossref记录。
def method(code,key,cn,venue,year,section,priority,scope,summary,use,limit):
 d=json.loads((D/('crossref_'+key+'.json')).read_text())['message']['items'][0]
 _method(code,d['title'][0],cn,venue,year,d.get('DOI',''),'https://doi.org/'+d['DOI'],section,priority,scope,summary,use,limit,'Crossref正式题录',d.get('author',[]))
def _method(code,title,cn,venue,year,doi,url,section,priority,scope,summary,use,limit,verification,authors=None,kind='conference'):
 authors=authors or []
 names=[(' '.join([a.get('given',''),a.get('family','')])).strip() for a in authors]
 papers.append(dict(code=code,title=title,chinese=cn,authors='; '.join(names),year=str(year),venue=venue,doi=doi,url=url,source=url,section=section,priority=priority,scope=scope,summary=summary,use=use,limit=limit,volume='',issue='',pages='',abstract='',verification=verification,kind=kind,country='国外期刊/会议'))
d=json.loads((D/'focaltversky_doi.json').read_text())['message']
_method('F25',d['title'][0],'Focal Tversky与改进Attention U-Net病灶分割','IEEE ISBI',2019,d['DOI'],'https://doi.org/'+d['DOI'],'四','必读','医学病灶不平衡学习','结合Focal Tversky损失与注意力U-Net，关注小病灶和前景背景不平衡。','用于解释Tversky中漏检/误检权衡及Focal调制，并核对当前非对称损失实现。','本项目损失是组合形式，不能宣称与原文完全一致；ISBI为医学影像专业会议。','Crossref正式题录',d.get('author',[]))
method('F26','uamt','不确定性感知自集成的半监督左心房分割','MICCAI',2019,'四','必读','不确定性引导学习','通过教师预测的不确定性选择较可靠的一致性监督，研究有限标注的三维分割。','用于区分“不确定性筛选监督”和本项目“不确定性加权困难边界”。','三维心脏且采用半监督设定，不可直接引用为FA渗漏有效性的证明。')
method('F27','unet','U-Net：生物医学图像分割卷积网络','MICCAI',2015,'三','必读','CNN分割基础','以编码器—解码器和跳跃连接融合定位细节与语义特征，奠定医学分割的重要基线。','用于基础模型介绍，并说明为何选U-Net作对照。','引用原始结构不意味着当前训练实现、损失和标签与原文一致。')
_method('F28','A Probabilistic U-Net for Segmentation of Ambiguous Images','Probabilistic U-Net：歧义图像的概率分割','NeurIPS',2018,'','https://proceedings.neurips.cc/paper/2018/hash/473447ac58e1cd7e96172575f48dca3b-Abstract.html','四','必读','多解标注与概率分割','结合条件变分建模与U-Net，为同一输入生成多个合理分割，显式处理标注歧义。','用于说明模糊边界可能存在多个合理答案，而不只是单一确定标签的预测误差。','概率采样分割与简单的p接近0.5权重不同；需区分方法层级。','NeurIPS官方论文页',[{'given':'Simon','family':'Kohl'},{'given':'Bernardino','family':'Romera-Paredes'},{'given':'Clemens','family':'Meyer'},{'given':'Jeffrey','family':'De Fauw'},{'given':'Joseph R.','family':'Ledsam'},{'given':'Klaus','family':'Maier-Hein'},{'given':'S. M. Ali','family':'Eslami'},{'given':'Danilo Jimenez','family':'Rezende'},{'given':'Olaf','family':'Ronneberger'}])
method('F29','fpn','用于目标检测的特征金字塔网络','CVPR',2017,'三','必读','多尺度特征融合','以自顶向下路径和横向连接构建融合语义的多尺度特征，兼顾不同大小目标。','用于解释ConvNeXt各stage特征经FPN融合的设计来源。','原始任务是检测；本项目分割解码器是适配，不是原版检测网络。')
method('F30','convnext','ConvNeXt：面向2020年代的卷积网络','CVPR',2022,'三','必读','现代CNN骨干','吸收现代网络设计经验改进纯卷积骨干，提供与Transformer竞争的视觉表征。','用于说明选择分层卷积主干的依据，并与ViT空间分辨率讨论衔接。','本项目权重来自DINOv3，需分别引用骨干结构和预训练来源。')
method('F31','swin','Swin Transformer：移位窗口层次化视觉Transformer','ICCV',2021,'三','推荐','Transformer基础','使用分层特征与移位窗口建模，在计算开销和跨窗口信息交互之间取得平衡。','用于CNN之后的架构演进，并引入基于Swin的医学分割。','通用视觉论文，不提供FA渗漏直接证据。')
method('F32','swinunet','Swin-Unet：类似U-Net的纯Transformer医学分割','ECCV 2022 Workshops（论文集2023）',2023,'三','推荐','Transformer医学分割','采用Swin模块构建U形编码解码结构，代表纯Transformer医学分割路线。','用于与TransUNet混合架构进行对比，回应提纲对新近方法脉络的要求。','准确来源为ECCV研讨会，不是ECCV主会；保留它因其与提纲直接相关，质量层级单独标注。')
method('F33','dino','DINO：自监督视觉Transformer的涌现特性','ICCV',2021,'三','必读','自监督预训练','通过无标签自蒸馏学习视觉特征，展示具有语义结构的表征能力。','用于解释DINO系列出发点及无标注预训练的意义。','自然图像表征性质不能直接推导FA分割性能。')
_method('F34','DINOv2: Learning Robust Visual Features without Supervision','DINOv2：无需监督学习鲁棒视觉特征','Transactions on Machine Learning Research（TMLR）',2024,'','https://openreview.net/forum?id=a68SUt6zFt','三','必读','通用视觉基础模型','通过规模化自监督训练和数据组织学习可迁移视觉特征，是DINO系列基础模型的重要阶段。','用于从DINO衔接到项目实际使用的DINOv3。','预印本始于2023年；这里按正式发表来源计数。原始通用性能不等于FA适配性能。','DBLP/作者公开记录与arXiv题名；OpenReview正文访问受限',[{'given':'Maxime','family':'Oquab'}],kind='journal')
method('F35','mae','MAE：掩码自编码器是可扩展的视觉学习器','CVPR',2022,'三','推荐','自监督重建预训练','以高比例图像块遮挡和重建任务学习表征，构成RETFound等模型的重要方法背景。','用于比较重建式与自蒸馏式自监督，并解释项目MAE域适配探索。','额外域适配不保证提升，需防止有限数据导致已有表征退化。')
method('F36','sam','SAM：Segment Anything','ICCV',2023,'三','必读','通用可提示分割','构建大规模提示式分割模型，支持点、框等提示驱动的掩码预测。','用于区分全自动分割与人工提示辅助分割，引出医学/FA适配问题。','不可把带GT框或模拟最优点击的性能当成无人工输入的自动性能。')
_method('F37','SAM 2: Segment Anything in Images and Videos','SAM2：图像与视频中的Segment Anything','ICLR',2025,'','https://openreview.net/forum?id=Ha6RTeWMd0','三','推荐','图像/视频可提示基础模型','将提示式分割扩展到图像和视频，利用记忆机制处理跨帧对象。','用于讨论动态FA可能利用时序的方向，以及点击细化的基础模型路线。','自然视频对象跟踪不等于荧光动力学建模；未找到足够高质量直接证据证明SAM2已解决FA渗漏分割。','DBLP/公开论文题录；arXiv题名与摘要；OpenReview正文访问受限',[{'given':'Nikhila','family':'Ravi'}])
ep('F38','38347140','图像分析验证中的指标陷阱','五','必读','医学影像评价规范',
'系统分析图像分析指标的常见误用、任务差异与聚合陷阱，强调正确指标选择。','用于说明像素级Dice、逐图均值、空掩码及小病灶处理会改变比较结果。','评价规范论文，不提供本课题具体性能改进。')
ep('F39','38347141','Metrics Reloaded：图像分析验证建议','五','推荐','医学影像评价规范',
'提出以任务属性和评价目标为导向的指标选择建议，鼓励可靠、透明的验证流程。','用于设计病灶级召回、边界指标、面积误差及临床相关性等补充指标。','不能用指标增加代替患者级外部验证。')
method('F40','peronamalik','Perona–Malik：各向异性扩散的尺度空间与边缘检测','IEEE TPAMI',1990,'四','选读','扩散/边缘保留基础','通过空间变化的扩散控制平滑与边缘保留，是经典的图像先验建模方法。','用于解释项目RDH相关探索中的扩散思想，作为可选技术背景。','经典方法不是新近基础模型，也不能把数学扩散直接等同真实荧光生理过程。')
for p in papers:
 if p['code']=='F40':p['kind']='journal'
 if p['code'] in ['F34','F37']:
  key='dinov2' if p['code']=='F34' else 'sam2'
  data=json.loads((D/('openalex_'+key+'.json')).read_text())
  matches=[r for r in data['results'] if r.get('primary_location',{}).get('source',{}).get('type') in ['journal','conference'] and r['title'].startswith('DINOv2' if key=='dinov2' else 'SAM 2:')]
  assert len(matches)==1
  r=matches[0]
  p['authors']='; '.join(a['author']['display_name'] for a in r.get('authorships',[]))
  p['verification']='OpenAlex正式发表题录及arXiv题名/摘要；OpenReview页面访问受限' if key=='dinov2' else 'OpenAlex正式发表题录；ICLR官方论文页及摘要'
  p['source']=r['id']
  if key=='sam2':p['url']=r['primary_location']['landing_page_url']
 if p['code']=='C20':p['pages']='7-13'
papers.sort(key=lambda p:p['code'])
assert len(papers)==60
assert len({p['code'] for p in papers})==60
assert sum(p['country']=='中国期刊' for p in papers)==20
assert sum(p['country']=='国外期刊/会议' for p in papers)==40
assert len({p['doi'].lower() for p in papers if p['doi']})==sum(bool(p['doi']) for p in papers)
(OUT/'60篇文献数据.json').write_text(json.dumps(papers,ensure_ascii=False,indent=2))
with (OUT/'60篇文献索引.csv').open('w',encoding='utf-8-sig',newline='') as f:
 fields=['code','country','chinese','title','authors','year','venue','doi','url','section','priority','scope','summary','use','limit','verification']
 w=csv.DictWriter(f,fieldnames=fields,extrasaction='ignore');w.writeheader();w.writerows(papers)
print('已整理',len(papers),'篇；中国期刊20，国外期刊/会议40。')
