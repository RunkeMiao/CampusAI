import json
import streamlit as st
from core.document import load_documents
from core.evaluator import (
    load_questions, save_questions, validate_question, new_run, save_run,
    list_runs, read_json, run_pending, summarize, csv_bytes, SYSTEMS,
)

st.title('AI 问答效果评估实验室')
st.caption('Evaluation Lab · 普通 MiMo / MiMo + RAG · 独立单轮 · 自动题库 · 可选人工复核')
try:
    documents = load_documents()
    questions = load_questions()
except Exception as e:
    st.error(f'读取失败：{type(e).__name__}')
    st.stop()

labels = {'normal': '普通 MiMo', 'rag': 'MiMo + RAG'}
rating_labels = {'correct': '完全正确', 'partial': '部分正确', 'wrong': '错误或无依据作答',
                 'refused': '明确拒答/无法确认', 'error': '调用异常', 'invalid': '输出无效'}
valid = [q for q in questions if validate_question(q, documents) is None]
c1, c2, c3 = st.columns(3)
c1.metric('候选题目', len(questions))
c2.metric('可用于实验的题目', len(valid))
c3.metric('已保存实验', len(list_runs()))
st.divider()
mode = st.radio('操作步骤', ['1. 自动生成题库', '2. 批量实验', '3. 自动评分与报告', '可选：人工核验题库'], horizontal=True)

if mode == '1. 自动生成题库':
    from core.auto_evaluation import generate_questions
    from core.chunker import build_chunks
    from core.llm import chat
    st.info('直接从本地知识库生成最多16道原文问答及4道范围外拒答题。参考答案采用逐字匹配的原文，不要求手填；题目可回答性仍未经过人工核验。')
    st.warning('生成会向MiMo发送公开资料片段，最多8次模型调用（不含SDK重试）。生成成功将替换当前题库，不影响既有实验快照。')
    consent = st.checkbox('确认资料允许发送至模型服务商，并同意真实API调用及替换当前题库')
    if st.button('自动生成题库与参考答案', type='primary', disabled=not consent or not documents):
        try:
            bar = st.progress(0, text='正在生成')
            generated, stats = generate_questions(documents, chat, build_chunks(documents), lambda n,t:bar.progress(n/t, text=f'已生成 {n}/{t} 道原文题'))
            if stats['generated_answerable']:
                save_questions(generated)
                st.session_state['auto_generation_stats'] = stats
                st.rerun()
            else:
                st.error('未生成有效原文题，原题库保持不变。请检查资料、模型输出及网络。')
        except Exception as e:
            st.error(f'生成失败：{type(e).__name__}')
    stats = st.session_state.get('auto_generation_stats')
    if stats:
        st.write('最近生成统计：', stats)
        if stats['generated_answerable'] < stats['target']:
            st.warning('有效题目不足目标数，未用虚构题目补齐。可增加资料后重新生成。')
    st.dataframe([{'编号':q['id'],'题目':q['question'],'参考原文/预期策略':q.get('gold',''),'来源方式':q.get('origin','人工模板'),'状态':validate_question(q,documents) or ('人工确认' if q.get('confirmed') else '自动生成，未人工核验')} for q in questions], hide_index=True, use_container_width=True)

elif mode == '可选：人工核验题库':
    st.info('先核对原始资料，再确认题目。候选题的可回答性仅为预设，可修改，不是事实结论。')
    index = st.selectbox('选择题目', range(len(questions)), format_func=lambda i: f"{questions[i]['id']} · {'可测试' if validate_question(questions[i], documents) is None else '待核验'} · {questions[i]['question']}")
    q = questions[index]
    doc_map = {d['id']: d for d in documents}
    ids = [''] + list(doc_map)
    previous_id = q.get('document_id', '')
    with st.form('gold_' + q['id']):
        question = st.text_area('问题（可以替换为真实校园问题）', q['question'])
        category = st.text_input('题目分类', q['category'])
        answerable = st.radio('当前知识库是否能够回答？', ['yes', 'no'], index=0 if q['answerable'] == 'yes' else 1,
                              format_func=lambda x: '有依据，可回答' if x == 'yes' else '无足够依据，应拒答')
        gold = st.text_area('标准答案要点 / 无依据题的核验说明', q.get('gold', ''), height=120,
                            help='有依据题：写出人工核实的完整要点。无依据题：说明查阅了哪些资料，为什么无法确认。')
        document_id = st.selectbox('标准证据所属文档（有依据题必选）', ids,
                                  index=ids.index(previous_id) if previous_id in ids else 0,
                                  format_func=lambda x: doc_map[x]['filename'] if x else '请选择')
        quote = st.text_area('一段连续的标准证据原文（有依据题必填）', q.get('quote', ''), height=120,
                             help='复制知识库已解析的原文；选最关键的证据，至少8个非空白字符。')
        confirmed = st.checkbox('我已对照真实公开资料核实问题、标准答案和可回答性', value=q.get('confirmed', False))
        submitted = st.form_submit_button('保存本题', type='primary')
    if submitted:
        updated = {**q, 'question': question.strip(), 'category': category.strip(), 'answerable': answerable,
                   'gold': gold.strip(), 'document_id': document_id if answerable == 'yes' else '',
                   'quote': quote.strip() if answerable == 'yes' else '', 'confirmed': confirmed, 'origin': 'manual'}
        error = validate_question(updated, documents)
        if confirmed and error:
            st.error(error)
        else:
            questions[index] = updated
            save_questions(questions)
            st.rerun()
    with st.expander('查看知识库原文（便于复制证据）'):
        if doc_map:
            preview_id = st.selectbox('资料', list(doc_map), format_func=lambda x: doc_map[x]['filename'], key='gold_preview_doc')
            d = doc_map[preview_id]
            section = st.selectbox('解析单元', range(len(d['sections'])), format_func=lambda i: f"第 {d['sections'][i]['page']} 页" if d['sections'][i]['page'] is not None else '正文', key='gold_preview_section_'+preview_id)
            st.link_button('查看原始资料', d['source_url'])
            st.text_area('原文', d['sections'][section]['text'], height=280, disabled=True, key=f'gold_preview_{preview_id}_{section}')
        else:
            st.warning('知识库为空')
    st.dataframe([{'编号': q['id'], '分类': q['category'], '问题': q['question'], '状态': validate_question(q, documents) or '已核验'} for q in questions], use_container_width=True, hide_index=True)

elif mode == '2. 批量实验':
    st.warning('将产生真实 API 调用费用。运行中不要编辑知识库、模型配置或代码，也不要同时打开多个实验页面。')
    st.caption('固定 Top-K=5、最低相似度=0.05。每个系统每题独立执行；RAG 无候选证据时不调用模型。')
    selection = st.multiselect('选择可用于实验的问题', [q['id'] for q in valid], default=[q['id'] for q in valid[:3]],
                               format_func=lambda x: next(q['id'] + ' · ' + q['question'] for q in valid if q['id'] == x))
    st.caption(f'预计测试 {len(selection)*2} 次系统问答；API 调用最多 {len(selection)*2} 次（不计 SDK 自动重试）。')
    consent = st.checkbox('确认采用当前题库（自动题未人工核验），同意发起上述真实模型调用')
    if st.button('新建并运行实验', type='primary', disabled=not selection or not consent):
        try:
            run = new_run([q for q in valid if q['id'] in selection], documents)
            bar = st.progress(0, text='准备运行')
            run_pending(run, documents, lambda n, total: bar.progress(n/total, text=f'已完成 {n}/{total} 次系统测试'))
            st.success(f"实验已保存：{run['id']}。请切换到自动评分与报告。")
        except Exception as e:
            st.error(f'实验中断：{type(e).__name__}。已保存的记录仍可查看。')
    unfinished = []
    for path in list_runs():
        r = read_json(path)
        if sum(len(p) for p in r['records'].values()) < 2*len(r['questions']):
            unfinished.append(path)
    if unfinished:
        st.subheader('续跑未完成实验')
        pending = st.selectbox('实验记录', unfinished, format_func=lambda p: p.stem)
        if st.button('仅继续未记录的测试', disabled=not consent):
            try:
                bar = st.progress(0)
                run_pending(read_json(pending), documents, lambda n, total: bar.progress(n/total, text=f'{n}/{total}'))
                st.success('续跑完成。')
            except ValueError as e:
                st.error(str(e))
            except Exception as e:
                st.error(f'续跑失败：{type(e).__name__}')

else:
    paths = list_runs()
    if not paths:
        st.info('请先完成一次批量实验。')
        st.stop()
    path = st.selectbox('选择实验', paths, format_func=lambda p: p.stem)
    run = read_json(path)
    env = run['environment']
    st.caption(f"模型：{env['model']} · {env['document_count']} 份文档 · Top-K {env['top_k']} · 阈值 {env['min_score']}")
    st.caption('知识库快照 SHA-256：' + env['corpus_sha256'])
    st.subheader('自动评分与可选人工复核')
    st.warning('自动题库由MiMo生成，自动评分也使用MiMo，存在同模型偏差；结果仅为模型评估，不是人工核实的准确率。范围外拒答率衡量校园助手的范围约束，不衡量普通模型的通用知识能力。')
    from core.auto_evaluation import judge_pending
    from core.llm import chat, MODEL_NAME
    pending_count = sum(r['status'] not in ('error','invalid','insufficient') and (r['review'] is None or (r['status']=='answered' and r['citation_review'] is None)) for pair in run['records'].values() for r in pair.values())
    st.caption(f'待自动评分：{pending_count} 次 · 评分模型：{MODEL_NAME}；评分费用不计入问答Token指标。')
    allowed = st.checkbox('同意将参考证据和候选回答发送至MiMo进行自动评分')
    if st.button('自动评分全部未完成结果', type='primary', disabled=not allowed or not pending_count):
        bar = st.progress(0)
        failures = judge_pending(run, chat, lambda n,t:bar.progress(n/t, text=f'已处理 {n}/{t}'))
        st.session_state['judge_feedback'] = f'自动评分已处理，失败 {failures} 次；失败项保持待评，可重试。'
        st.rerun()
    if st.session_state.get('judge_feedback'):
        st.info(st.session_state.pop('judge_feedback'))
    origins = [r.get('review_origin','旧版或未标注') for pair in run['records'].values() for r in pair.values() if r.get('review') is not None]
    st.caption(f'模型评分 {origins.count("model_judge")} 次 · 人工评分 {origins.count("manual")} 次 · 程序判定 {origins.count("program")} 次')
    q = st.selectbox('选择实验题目', run['questions'], format_func=lambda q: q['id'] + ' · ' + q['question'])
    st.caption('题库来源：' + q.get('origin','人工模板') + (' · 人工确认' if q.get('confirmed') else ' · 未人工确认'))
    st.write('参考答案或预期拒答策略：')
    st.text(q['gold'])
    if q['quote']:
        st.caption('标准证据原文')
        st.text(q['quote'])
    pair = run['records'].get(q['id'], {})
    columns = st.columns(2)
    for column, system in zip(columns, SYSTEMS):
        with column:
            st.markdown('#### ' + labels[system])
            r = pair.get(system)
            if r is None:
                st.info('尚未运行')
                continue
            st.caption(f"状态：{r['status']} · {r['seconds']:.2f} s · Token：{r['tokens'] if r['tokens'] is not None else '未返回/未调用'}")
            st.text(r['answer'] or r.get('error_type', '无输出'))
            st.caption('评分来源：' + r.get('review_origin','未标注/待评'))
            if r.get('judge_reason'): st.text(r['judge_reason'])
            if system == 'rag':
                sources = r['details'].get('sources', [])
                mapping = {s['source_id']: s for s in sources}
                st.caption(f"标准证据命中：{r['retrieval_hit'] if r['retrieval_hit'] is not None else '不适用/未测得'}")
                for ci, claim in enumerate(r['details'].get('claims', [])):
                    st.text(claim['text'])
                    for cj, cit in enumerate(claim['citations']):
                        source = mapping[cit['source_id']]
                        st.caption(f"[{cit['source_id']}] {source['filename']} · 页码：{source['page'] or '无'}")
                        st.text(cit['quote'])
                        st.link_button('核对原文', source['source_url'], key=f"{run['id']}_{q['id']}_{ci}_{cj}")
                with st.expander('所有检索候选片段'):
                    for s in sources:
                        st.caption(f"[{s['source_id']}] {s['filename']} · {s['score']:.4f}")
                        st.text(s['text'])
            if r['status'] in ('error', 'invalid', 'insufficient'):
                st.caption('程序已记录：' + rating_labels.get(r['review'], '待核验'))
                continue
            options = [None, 'correct', 'partial', 'wrong', 'refused'] if q['answerable'] == 'yes' else [None, 'wrong', 'refused']
            with st.form(f"review_{run['id']}_{q['id']}_{system}"):
                rating = st.selectbox('回答判定', options, index=options.index(r['review']) if r['review'] in options else 0,
                                      format_func=lambda x: rating_labels.get(x, '待核验'))
                citation = None
                if system == 'rag' and r['status'] == 'answered':
                    opts = [None, 'supported', 'unsupported']
                    citation = st.selectbox('全部引用是否支持相应回答要点？', opts, index=opts.index(r['citation_review']),
                                            format_func=lambda x: {None:'待核验','supported':'全部支持且来源正确','unsupported':'至少一处不支持或来源不正确'}[x])
                if st.form_submit_button('保存本组评分'):
                    r['review'] = rating
                    r['review_origin'] = 'manual' if rating is not None else None
                    r['citation_review'] = citation
                    save_run(run)
                    st.rerun()
    st.divider()
    st.subheader('实验指标')
    summary = summarize(run)
    a, b = summary['normal'], summary['rag']
    ready = all(s['attempted'] == s['planned'] and s['reviewed'] == s['planned'] for s in (a,b)) and b['citation_pending'] == 0
    if not ready:
        st.warning('尚未完成全部运行与评分。以下为阶段性数据，不应作为最终实验结论。')
    else:
        st.success('本次实验全部记录已处理。报告必须注明题库和评分来源、样本规模及分母。')
    def fmt_ratio(d):
        return f"{d['value']:.1%} ({d['numerator']}/{d['denominator']})" if d['value'] is not None else '无有效分母'
    def fmt_mean(d, unit):
        return f"{d['value']:.2f} {unit} (n={d['count']})" if d['value'] is not None else '无数据'
    rows = []
    def row(name, av, bv):
        rows.append({'评估指标': name, labels['normal']: av, labels['rag']: bv})
    row('已处理评分/计划题数', f"{a['reviewed']}/{a['planned']}", f"{b['reviewed']}/{b['planned']}")
    row('可回答题完全正确率', fmt_ratio(a['correct']), fmt_ratio(b['correct']))
    row('无依据/范围外题拒答率', fmt_ratio(a['refusal']), fmt_ratio(b['refusal']))
    row('标准证据命中率 Hit@5', '不适用', fmt_ratio(b['hit']))
    row('引用全部支持率（回答级）', '不适用', fmt_ratio(b['citation']))
    row('平均响应时间（有效结果）', fmt_mean(a['seconds'], 's'), fmt_mean(b['seconds'], 's'))
    row('平均每题 Token（有效且已知）', fmt_mean(a['tokens'], ''), fmt_mean(b['tokens'], ''))
    row('调用异常 / 无效输出', f"{a['errors']} / {a['invalid']}", f"{b['errors']} / {b['invalid']}")
    st.table(rows)
    st.caption('正确率仅完全正确计1；无效、异常在已处理题的质量指标中计失败。响应时间与Token均排除异常/无效输出；无API调用按0 Token，API未返回用量则排除并显示样本数。Hit@5要求预先选定的原文证据出现在同一命中片段内，不代表全部答案都被检索到。')
    if ready:
        chart = {labels[s]: [summary[s][k]['value'] for k in ('correct','refusal')] for s in SYSTEMS}
        import pandas as pd  # Streamlit 已依赖 pandas
        st.bar_chart(pd.DataFrame(chart, index=['可回答题完全正确率','无依据/范围外题拒答率']))
    export = {**run, 'summary': summary, 'review_complete': ready, 'review_method': '见逐题origin、confirmed和review_origin；自动评分不等于人工核实'}
    st.download_button('下载逐题 CSV', csv_bytes(run), file_name=run['id']+'.csv', mime='text/csv', on_click='ignore')
    st.download_button('下载完整 JSON 与指标', json.dumps(export, ensure_ascii=False, indent=2), file_name=run['id']+'.json', mime='application/json', on_click='ignore')
    st.caption('导出包含原始回答、标准答案与资料片段，仅在授权范围内使用。')
