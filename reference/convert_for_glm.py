#准备chatglm训练集
import json
import os

input_path = "./data/ori_data/train.json"
save_ner = "./data/glm_data/ner_glm.json"
save_re  = "./data/glm_data/re_glm.json"

os.makedirs("./data/glm_data", exist_ok=True)

ner_data = []
re_data = []

with open(input_path, "r", encoding="utf-8") as f:
    for line in f:
        d = json.loads(line.strip())
        text = d["text"]
        spo_list = d["spo_list"]

        #NER 数据
        entities = []
        for spo in spo_list:
            h = spo["h"]["name"]
            t = spo["t"]["name"]
            entities.append(f"故障设备：{h}")
            entities.append(f"故障现象：{t}")

        ner_output = "；".join(entities)

        ner_data.append({
            "instruction": "请从文本中抽取故障设备和故障现象实体。",
            "input": text,
            "output": ner_output
        })

        #RE 数据
        relations = []
        for spo in spo_list:
            h = spo["h"]["name"]
            t = spo["t"]["name"]
            r = spo["relation"]
            relations.append(f"{h}-{r}-{t}")

        re_output = "；".join(relations)

        re_data.append({
            "instruction": "请抽取文本中的三元组（头实体-关系-尾实体）。",
            "input": text,
            "output": re_output
        })

# 保存
with open(save_ner, "w", encoding="utf-8") as f:
    json.dump(ner_data, f, ensure_ascii=False, indent=2)

with open(save_re, "w", encoding="utf-8") as f:
    json.dump(re_data, f, ensure_ascii=False, indent=2)

print("转换完成！NER 和 RE 数据已生成。")
