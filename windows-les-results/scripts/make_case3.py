import os, io

base = r"D:\ai工作区"
files = [
    "LComni-备忘.md",
    "本轮总结.md",
    "WebGPU端侧多模态优化-阶段报告.md",
    "移动端适配与优化-阶段报告-2026-12-21.md",
    "界面与交互缺陷修复记录.md",
    "omni WebGPU-预填充8倍退化撤回与显存侧后果-缺陷报告.md",
]
chunks = []
for fn in files:
    p = os.path.join(base, fn)
    if os.path.exists(p):
        with open(p, "r", encoding="utf-8") as f:
            chunks.append(f.read())
text = "\n\n".join(chunks)
# target about 8100 chars -> ~4124 tokens on the qwen35moe tokenizer (aligned with Mac RESULTS_1225.md)
limit = 8137
if len(text) > limit:
    cut = text.rfind("\n", 0, limit)
    text = text[:cut] if cut > 0 else text[:limit]
q = "\n\nSummarize the main points of the document above in about 100 words. Be concise and do not list every detail."
with open(r"D:\ai工作区\les-bench\case3.txt", "w", encoding="utf-8") as f:
    f.write(text + q)
print("chars", len(text), "written", len(text + q))
