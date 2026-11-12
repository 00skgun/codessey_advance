"""Standalone local review page; human confirmations start unchecked."""
import json

import pandas as pd

from .common import ARTIFACTS


def main():
    folder = ARTIFACTS / 'error_analysis'
    frame = pd.read_csv(folder / 'error_analysis.csv').fillna('')
    records = frame.to_dict(orient='records')
    document = r'''<!doctype html>
<html lang="ko"><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1">
<title>오분류 40건 직접 검토</title>
<style>
*{box-sizing:border-box}body{margin:0;background:#f2f5f8;color:#1d2939;font-family:"Malgun Gothic",sans-serif;line-height:1.6}
header{background:#152e4a;color:white;padding:32px max(24px,calc((100vw - 1180px)/2))}h1{margin:0;font-size:28px}header p{max-width:850px;color:#dbe6f1}
main{max-width:1180px;margin:auto;padding:24px}.toolbar{display:flex;gap:12px;align-items:center;flex-wrap:wrap;padding:18px;background:white;border-radius:12px;margin-bottom:24px;position:sticky;top:0;z-index:2;box-shadow:0 3px 12px #0001}
input,textarea,select,button{font:inherit}input[type=text],textarea,select{width:100%;border:1px solid #c4ceda;border-radius:7px;padding:8px;color:#1d2939;background:white}textarea{min-height:82px;resize:vertical}button{border:0;border-radius:8px;padding:11px 17px;background:#1c609b;color:white;cursor:pointer}.toolbar input{width:200px}
.grid{display:grid;grid-template-columns:repeat(2,minmax(0,1fr));gap:20px}.card{border:1px solid #d4deea;background:white;border-radius:12px;padding:20px}.top{display:flex;gap:18px;margin-bottom:14px}.top img{width:128px;height:128px;image-rendering:pixelated;border-radius:6px}.card h2{font-size:18px;margin:0 0 8px}.muted{font-size:13px;color:#52647b}.field{display:block;font-size:14px;margin:10px 0}.check{display:flex;gap:10px;padding:12px;background:#edf5ff;border-radius:8px;margin-top:14px}.status{font-weight:bold}.note{background:#fff1d2;padding:14px;border-radius:8px;margin-bottom:20px}@media(max-width:750px){.grid{grid-template-columns:1fr}.toolbar{position:static}header{padding:24px}}
</style>
<header><h1>틀린 이미지 40건을 직접 확인하기</h1><p>실제 Validation 오분류입니다. 아래 태그는 AI의 시각 검토 초안입니다. 이미지와 관찰 근거를 보고 필요한 부분을 고친 뒤, 직접 확인한 사례에만 체크하세요.</p></header>
<main><div class="note">원본은 32×32 픽셀입니다. 크게 표시해도 세부 정보가 복원되지는 않습니다. 원인 태그는 관찰에 따른 가설이며 라벨 오류를 확정하지 않습니다. 이 페이지는 로컬 파일이며 체크 내용은 CSV 저장 버튼을 눌러 내려받아야 보존됩니다.</div>
<div class="toolbar"><label>검토자 <input id="reviewer" type="text" placeholder="직접 확인한 사람의 이름"></label><span id="status" class="status"></span><button id="save">검토한 CSV 저장</button></div><div id="cards" class="grid"></div></main>
<script>
const rows = __ROWS__;
const fields = __FIELDS__;
const tags = ['데이터 품질','배경/잡음','클래스 유사성','라벨 오류 의심','모델 한계'];
const cards = document.getElementById('cards');
const escape = s => String(s).replace(/[&<>"']/g, c => ({'&':'&amp;','<':'&lt;','>':'&gt;','"':'&quot;',"'":'&#39;'}[c]));
rows.forEach((r,i) => {
 const card=document.createElement('article');card.className='card';
 card.innerHTML=`<div class="top"><img src="${escape(r.image_path)}" alt="오분류 원본 ${r.case_id}"><div><h2>#${r.case_id} ${escape(r.true_class)} → ${escape(r.predicted_class)}</h2><div>예측 확률 ${Number(r.confidence).toFixed(3)}</div><div class="muted">${escape(r.sample_id)}<br>모델: Linear Probing<br>Validation</div></div></div><label class="field">실패 원인 가설<select data-field="failure_tag">${tags.map(t=>`<option ${t===r.failure_tag?'selected':''}>${escape(t)}</option>`).join('')}</select></label><label class="field">눈으로 확인한 근거<textarea data-field="visual_evidence">${escape(r.visual_evidence)}</textarea></label><label class="field">개선 방향<textarea data-field="suggested_action">${escape(r.suggested_action)}</textarea></label><label class="field">추가 검토 의견<textarea data-field="human_notes">${escape(r.human_notes)}</textarea></label><label class="check"><input type="checkbox" data-field="human_reviewed" ${r.human_reviewed===true?'checked':''}>이 이미지를 직접 보고 위 설명을 확인했습니다.</label>`;
 card.querySelectorAll('[data-field]').forEach(input=>input.addEventListener('input',()=>{r[input.dataset.field]=input.type==='checkbox'?input.checked:input.value;update();}));cards.append(card);
});
function update(){document.getElementById('status').textContent=`직접 확인 ${rows.filter(r=>r.human_reviewed===true).length} / ${rows.length}건`;}
document.getElementById('save').addEventListener('click',()=>{
 const reviewer=document.getElementById('reviewer').value.trim();
 if(rows.some(r=>r.human_reviewed===true)&&!reviewer){alert('직접 검토한 사람의 이름을 입력해 주세요.');return;}
 const exported=rows.map(r=>({...r,human_reviewer:r.human_reviewed===true?reviewer:'',human_reviewed:r.human_reviewed===true?'True':'False'}));
 const csvCell=v=>'"'+String(v??'').replace(/"/g,'""')+'"';
 const csv='\ufeff'+[fields.map(csvCell).join(','),...exported.map(r=>fields.map(f=>csvCell(r[f])).join(','))].join('\r\n');
 const url=URL.createObjectURL(new Blob([csv],{type:'text/csv;charset=utf-8'}));const a=document.createElement('a');a.href=url;a.download='error_analysis_reviewed.csv';a.click();setTimeout(()=>URL.revokeObjectURL(url),1000);
});update();
</script></html>'''
    document = document.replace('__ROWS__', json.dumps(records, ensure_ascii=False).replace('</', '<\\/'))
    document = document.replace('__FIELDS__', json.dumps(frame.columns.tolist()))
    (folder / 'review.html').write_text(document, encoding='utf-8')
    print(folder / 'review.html')


if __name__ == '__main__':
    main()
