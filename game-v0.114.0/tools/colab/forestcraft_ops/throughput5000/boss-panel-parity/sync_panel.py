"""Install and index the source that the accepted roles actually loaded."""
from pathlib import Path
import os
import time
from package_panel import here,root,run,read,record,sha,entry,tests
from integrate_course import atom
import sync_course

def sync():
    if not (here/"g4-admission.json").is_file():
        print("Waiting for the matching learner's committed optimizer rows")
        return
    release=read(here/"g4-release.json")
    for role in ("g4","public","tpu"):
        assert read(here/(role+"-suite.json"))["native"]==release["native"]
    gp=read(here/"g4-admission.json")
    assert gp["native_sha"]==release["native"] and len(gp["ranks"])==14
    assert read(here/"tpu-admission.json")["native_mappings"]["native"]==release["native"]
    project={}
    for rel,(previous,current) in read(here/"source-changes.json").items():
        n="engine/Sts2Headless/"+rel
        assert sha(root/n) in (previous,current) and sha(here/"candidate"/n)==current
        atom(here/"candidate"/n,root/n);project[n]=current
    for n,src in tests.items():
        assert not (root/n).exists() or sha(root/n)==sha(src)
        atom(src,root/n);project[n]=sha(src)
    for name in ("Sts2Headless.dll","Sts2Headless.pdb"):
        dest=root/entry/name
        if name.endswith(".dll"):assert sha(dest) in (release["source_native"],release["native"])
        atom(here/"published"/name,dest)
    assert sha(root/entry/"Sts2Headless.dll")==release["native"]
    doc=root/"tools/colab/shadowverse_boss_curriculum.md"
    pools=read(here/"full-run-pools.json")
    assert pools["native"]==release["native"] and pools["combinations"]==210
    assert pools["new_runs"]==pools["act_two_restores"]==420 and pools["cards_per_pool"]==[96,152]
    note=("安与古蕾娅共用一手牌。场上只剩一人时，策略继续从存活者读取手牌、牌堆、遗物与本回合预告总伤害。"
          "普通眩晕保留面板的手牌排列，并标记受眩晕影响的卡。若手中有灵气牌，只有仍可执行的牌显示伤害。"
          "用游戏中的口哨实际施加眩晕，全手受阻和仅灵气牌行动两种场面的回合预告分别为 0 和 12。"
          "[两人首领与眩晕实测](../../python/runs/forestcraft_colab/performance_5000/boss-panel-parity/rules.json)")
    pool_note=("对全部 210 种四体系组合，分别用同一种子在普通首领和影之诗首领模式创建 A10 跑局。"
               "两种模式的玩家面板均显示所选四个体系，两边实际生成的卡池逐张相同，每组有 96 至 152 张可用牌。"
               "用另一个种子和不同的四体系请求恢复这 420 份玩家快照，第二幕全部保留原来的卡池、体系和首领模式。"
               "[逐组合开局与读档记录](../../python/runs/forestcraft_colab/performance_5000/boss-panel-parity/full-run-pools.json)")
    body=doc.read_text()
    anchor="\n## 如何核验第二个 70%"
    assert anchor in body
    additions=[paragraph for paragraph in (note,pool_note) if paragraph not in body]
    if additions:
        temp=doc.with_suffix(".pending");temp.write_text(body.replace(anchor,"\n"+"\n\n".join(additions)+"\n"+anchor));os.replace(temp,doc)
    record("public-integrated",dict(native=release["native"],project=project,at=time.time()))
    sync_course.sync(panel=here)

if __name__=="__main__":sync()
