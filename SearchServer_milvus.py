import gradio as gr
from collections import defaultdict
from models.MilvusTools import MilvusTools
from models.MysqlTools import MysqlTools
from M2Embedding import M2Embedding
import json
import pandas as pd

milvusTool = MilvusTools()
m2emb = M2Embedding()
mysqlTool = MysqlTools()

# 关键词搜索
def seach1(keywords):
    emb = m2emb.extract_text_feature(keywords)
    res = milvusTool.search("pic_info", "pic_vec", [emb],1000)

    files = []
    for r in res:
        code = r.entity.get('pcode')
        ts = r.entity.get('ts')
        img_url = "http://10.61.1.62/images/"+code+"/"+str(ts).zfill(5)+".jpg"
        files.append(img_url)
    return files

# 以图搜图
def seach2(path):
    emb = m2emb.extract_feature(path)
    res = milvusTool.search("pic_info", "pic_vec", [emb], 1000)
    files = []
    for r in res:
        code = r.entity.get('pcode')
        ts = r.entity.get('ts')
        img_url = "http://10.61.1.62/images/"+code+"/"+str(ts).zfill(5)+".jpg"
        files.append(img_url)
    return files

# 高光时刻检索
def seach3(keywords, pcode):
    """
    根据关键词和产品代码进行搜索，返回最相关的视频片段信息。
    
    :param keywords: 搜索关键词，用于提取特征向量。
    :param pcode: 产品代码，用于限定搜索范围。
    :return: 最终搜索结果，以JSON字符串形式返回。
    """
    # 从关键词中提取文本特征向量
    emb = m2emb.extract_text_feature(keywords)
    # 在数据库中进行向量搜索，找到与关键词最相似的图片信息
    if pcode != '':
        filter = "pcode =='"+pcode+"'"
    else:
        filter = ""
    res = milvusTool.search_h("pic_info", "pic_vec", [emb], 1000, filter)
    
    # 初始化存储文件代码、时间戳和距离的列表
    codes = []
    tss = []
    dists = []
    # 提取搜索结果中的文件代码、时间戳和距离信息
    for r in res:
        codes.append(r.entity.get('pcode'))
        tss.append(r.entity.get('ts'))
        dists.append(r.distance)
    # 将提取的信息转换为DataFrame格式
    results_dict = {
        'filecode': codes,
        'ts': tss,
        'dist': dists
    }
    print(results_dict)
    results_df = pd.DataFrame(data=results_dict)
    
    # 对搜索结果进行处理，保留每个文件中距离最大的片段
    grouped = results_df.groupby('filecode')
    result_df = grouped.apply(lambda x: x[x['dist'] == x['dist'].max()]).reset_index(drop=True)
    # 过滤掉距离小于0.28的片段
    result_df = result_df[result_df['dist'] > 0.28]
    # 按距离降序排列
    result_df = result_df.sort_values(by='dist', ascending=False)
    results2_df = results_df[results_df['filecode'].isin(result_df['filecode'])]
    # 过滤掉距离小于0.25的片段
    results2_df = results2_df[results2_df['dist'] > 0.25]
    
    # 组装最终的搜索结果
    ret_result = []
    for file in result_df['filecode']:
        file_df = results2_df[results2_df['filecode'] == file].sort_values('ts')
        result = {}
        result['filecode'] = file
        result['best_seg'] = {}
        result['segs'] = []
        seg = {}
        # 对每个文件的片段进行处理，合并连续的片段
        for index, row in file_df.iterrows():
            if (len(seg) == 0):
                # 初始化片段
                seg['start'] = row['ts']
                seg['end'] = row['ts']
                seg['dist'] = row['dist']
                continue
            elif (row['ts'] - seg['end'] <= 10):
                # 合并连续片段
                seg['end'] = row['ts']
                if (row['dist'] > seg['dist']):
                    seg['dist'] = row['dist']
                continue
            # 更新最佳片段和普通片段列表
            if ((seg['start'] != seg['end']) and (seg['dist'] > 0.28)):
                if ((len(result['best_seg']) == 0) or (seg['dist'] > result['best_seg']['dist'])):
                    result['best_seg'] = seg
                result['segs'].append(seg)
            seg = {}
            seg['start'] = row['ts']
            seg['end'] = row['ts']
            seg['dist'] = row['dist']
        # 处理最后一个片段
        if ((seg['start'] != seg['end']) and (seg['dist'] > 0.28)):
            if ((len(result['best_seg']) == 0) or (seg['dist'] > result['best_seg']['dist'])):
                result['best_seg'] = seg
            result['segs'].append(seg)
        # 添加经过处理的搜索结果到列表
        if ((len(result['best_seg']) == 0)):
            print(result)
        else:
            ret_result.append(result)
    # 对最终结果进行排序，按最佳片段的距离降序排列
    if (len(ret_result) > 0):
        sorted_result = sorted(ret_result, key=lambda result: result['best_seg']['dist'], reverse=True)
    else:
        sorted_result = []
    # 将排序后的结果转换为JSON字符串返回
    return json.dumps(sorted_result, ensure_ascii=False)

# 影人搜索
def seach4(keywords):
    sql = "select * from person_p_info where personname = '"+keywords+"' limit 100"
    res = mysqlTool.get_all(sql)
    files = []
    for r in res:
        code = r[6].replace('Umai:PROG/', 'BESTVP')
        timeinfo = json.loads(r[5])
        for interval in timeinfo:
            # print(f'interval: {interval}')
            pic_num = int(interval["s"]+1)
            img_url = "http://10.61.1.62/images/"+code+"/"+str(pic_num).zfill(5)+".jpg"
            files.append((img_url,code+"/"+str(pic_num).zfill(5)+".jpg"))
    return files

if __name__ == '__main__':

    app1 = gr.Interface(title="场景行为关键词搜图",
                        css="",
                        fn=seach1,
                        inputs  = gr.Textbox(type="text", elem_id='keywords', label="关键词"),
                        outputs=gr.Gallery(label="查询结果").style(columns=4))
    
    app2 = gr.Interface(title="以图搜图",
                        css="",
                        fn=seach2,
                        inputs=[gr.Image(type="pil", label="图片")],
                        outputs=gr.Gallery(label="查询结果").style(columns=4))
    
    app3 = gr.Interface(title="高光检索",
                        css="",
                        fn=seach3,
                        inputs  = [gr.Textbox(type="text", elem_id='keywords', label="关键词"),gr.Textbox(type="text", elem_id='pcode', label="节目code")],
                        outputs= gr.JSON(label="搜索结果"))
    
    app4 = gr.Interface(title="影人搜图",
                        css="",
                        fn=seach4,
                        inputs  = gr.Textbox(type="text", elem_id='personname', label="影人名"),
                        outputs=gr.Gallery(label="查询结果").style(columns=4))
    
    demo = gr.TabbedInterface(
                          [app1, app2, app3, app4],
                          tab_names=["场景行为关键词搜索","以图搜图","高光时刻","影人搜索"],
                        #   title="多选项卡demo"
                          )
    
    demo.launch(inline=True, height=100, share=True)
