# 编译与格式检查记录

- 源目录：`papers/revision-resubmission/`（原稿 `papers/wacv-2027-author-kit-template/` 未改）
- 命令：`latexmk -pdf -interaction=nonstopmode main.tex`
- 结果：`main.pdf`，**10 pages**，**无 Overfull \hbox**
- 已修：多张宽表 `\resizebox{\columnwidth}{!}`；dataset 表列宽；补 `figures/answerable_vs_all_delta.png`
- 说明：当前仍为 **WACV 双栏 review 模板**；定会后需换成目标模板（如 ICPR LNCS / ICIP IEEE）
