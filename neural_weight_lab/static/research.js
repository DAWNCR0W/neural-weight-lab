/* Research protocols use real asynchronous jobs; the original editor stays usable. */
window.NWLResearch = function ({api, state, esc, number, toast, render, refreshAfterEdit, runAction}) {
  const encode = value => JSON.stringify(value, null, 2);
  const sample = (prompt, target, group = 'sample') => ({prompt, target, group});
  const labels = {benchmark:'생성 평가',multiple_choice:'객관식 평가',campaign:'누적 편집',guarded_optimize:'검증한 편집',activation_patch:'활성화 패칭',profile:'대조 프로파일',sae_train:'희소 특징 · SAE',sae_import:'외부 SAE',directional:'방향별 민감도',certificate:'선형 회로 경계'};
  const s = {kind:'benchmark',jobs:[],results:{},modules:[],artifacts:[],resource:null,validation:null,pending:false,timer:null,pollFailures:0,seen:new Set(),
    fields:{dataset:[{id:'edit-1',...sample('hello',' world'),split:'edit'},{id:'validation-1',...sample('good',' morning'),split:'validation'},
      {id:'holdout-1',...sample('the sky is',' blue'),split:'holdout'},{id:'holdout-2',...sample('안녕',' 세계'),split:'holdout'}].map(row=>JSON.stringify(row)).join('\n'),
      split:'holdout',maxTokens:'16',bootstrap:'1000',module:'mlp',clean:'hello',corrupt:'jello',target:' world',features:'',
      choiceDataset:encode(window.NWLExamples.multipleChoice),choiceNormalization:'sum',campaignPlan:encode(window.NWLExamples.campaign),
      saeSource:'external-sae',saeSourceURL:'',saeRevision:'',saeLicense:'',
      targets:encode([sample('hello',' world','target')]),preserve:encode([sample('good',' morning','preserve')]),holdout:encode([sample('the sky is',' blue','holdout')]),
      step:'0.01',probe:'0.005',maxParameters:'256',preserveDrop:'0.001',holdoutDrop:'0.001',
      profile:encode([{...sample('hello',' world'),label:1,split:'discovery'},{...sample('1 + 1 =',' 2'),label:0,split:'discovery'},
        {...sample('good',' morning'),label:1,split:'holdout'},{...sample('2 + 2 =',' 4'),label:0,split:'holdout'}]),
      saeTrain:encode([sample('hello',' world'),sample('good',' morning'),sample('1 + 1 =',' 2'),sample('2 + 2 =',' 4')]),
      saeHoldout:encode([sample('the sky is',' blue'),sample('안녕',' 세계')]),saeFeatures:'32',saeSteps:'100',artifact:'',feature:'0',featureScale:'0',coordinates:'',certificateCoordinates:'[[0,0],[0,1]]',epsilon:'0.01'}};
  const field = (name,label,{rows,type='text',value,min,max,step}={}) => `<label>${label}${rows?`<textarea data-research-field="${name}" rows="${rows}">${esc(value??s.fields[name])}</textarea>`:`<input data-research-field="${name}" type="${type}" value="${esc(value??s.fields[name])}" ${min!==undefined?`min="${min}"`:''} ${max!==undefined?`max="${max}"`:''} ${step?`step="${step}"`:''}>`}</label>`;
  const jsonField = (name,label) => field(name,label,{rows:7});
  const numeric = (name,label,min=0,max=10000,step='any') => field(name,label,{type:'number',min,max,step});
  const parsed = name => {try{return JSON.parse(s.fields[name]);}catch{throw new Error(`${name}: 올바른 JSON을 입력하세요.`);}};
  const arrayNumbers = value => value.trim()?value.split(',').map(x=>{const n=Number(x.trim());if(!Number.isInteger(n)||n<0)throw new Error('특징 번호는 0 이상의 정수로 입력하세요.');return n;}):null;
  const moduleField = () => `<label>개입할 모듈<select data-research-field="module">${s.modules.map(m=>`<option value="${esc(m.name)}" ${m.name===s.fields.module?'selected':''}>${esc(m.name)} · ${esc(m.type)}</option>`).join('')}</select></label>`;
  const selection = () => `<div class="research-selection"><span>선택한 텐서</span><code>${esc(state.tensor||'없음')}</code><span>좌표</span><code>[${esc(state.selection?.indices?.join(', ')||'')}]</code></div>`;
  const statusLabel = j => ({queued:'대기',running:j.cancel_requested?'취소 요청 · 복구 대기':'실행 중',succeeded:'완료',cancelled:'취소됨',failed:'실패'})[j.status];
  function jobsView(){return s.jobs.slice(0,8).map(j=>`<div class="research-job" data-job="${esc(j.id)}"><span class="badge ${j.status==='failed'?'warning':j.status==='succeeded'?'accent':'neutral'}">${statusLabel(j)}</span><span>${esc(labels[j.kind]||j.kind)} <small>r${j.model_revision}</small></span>${['queued','running'].includes(j.status)?`<button class="small ghost" data-action="research-cancel" data-id="${esc(j.id)}" ${j.cancel_requested?'disabled':''}>취소</button>`:`<button class="small ghost" data-action="research-result" data-id="${esc(j.id)}">결과</button>`}</div>`).join('')||'<p class="caption">실험을 실행하면 작업 상태가 여기에 표시됩니다.</p>';}
  const raw = result => `<details class="json-details"><summary>전체 측정값 · 프로토콜 · 범위</summary><pre>${esc(encode(result))}</pre></details>`;
  const resultKey = job => job.kind==='sae_evaluate'?(job.result?.manifest?.schema==='nwl-external-sae-v1'?'sae_import':'sae_train'):job.kind;
  function metricTable(metrics){return `<div class="table-wrap"><table><thead><tr><th>지표</th><th class="numeric">값</th></tr></thead><tbody>${Object.entries(metrics||{}).filter(([,v])=>typeof v==='number'||v===null).map(([k,v])=>`<tr><td>${esc(k)}</td><td class="numeric">${number(v)}</td></tr>`).join('')}</tbody></table></div>`;}
  function resultView(){
    const envelope=s.results[s.kind];if(!envelope)return '<div class="result-placeholder"><h3>측정 결과가 여기에 표시됩니다.</h3><p>작업은 현재 모델 세션과 revision에 연결됩니다.</p></div>';
    if(envelope.error)return `<div class="callout warning"><p>${esc(envelope.error)}</p></div>`;
    const r=envelope.result,stale=envelope.session_id!==state.server.session_id||envelope.model_revision!==state.server.model.revision;
    let html=`<p class="caption">${stale?'과거 모델의 결과 · 현재 가중치와 다릅니다.':'현재 모델에서 측정한 결과'} · r${envelope.model_revision}</p>`;
    if(r.warnings?.length)html+=`<div class="callout warning"><div>${r.warnings.map(w=>`<p>${esc(w)}</p>`).join('')}</div></div>`;
    if(r.journal_warning)html+=`<div class="callout warning"><p>SAE 파일은 저장됐지만 실험 기록의 저장 여부를 확인하지 못했습니다.</p><p>${esc(r.journal_warning)}</p></div>`;
    if(r.known_demo_training_overlap?.length)html+=`<p class="info-note">선택한 예제 중 ${r.known_demo_training_overlap.length}개가 데모 모델의 학습 문장과 겹칩니다. 이 결과를 독립적인 능력 향상으로 해석할 수 없습니다.</p>`;
    if(s.kind==='benchmark'){
      const before=r.baseline?.aggregate||{},after=r.current?.aggregate||{},diff=r.difference?.aggregate||{};
      html+=`<div class="table-wrap"><table><thead><tr><th>지표</th><th class="numeric">원본</th><th class="numeric">현재</th><th class="numeric">변화</th></tr></thead><tbody>${['exact_match','normalized_exact_match','token_f1','mean_target_logprob'].map(k=>`<tr><td>${esc(k)}</td><td class="numeric">${number(before[k])}</td><td class="numeric">${number(after[k])}</td><td class="numeric">${number(typeof diff[k]==='number'?diff[k]:diff[k]?.mean_delta)}</td></tr>`).join('')}</tbody></table></div><p class="info-note">정답률·F1은 0~1 범위입니다. 로그확률의 증가와 정답률의 증가는 별개의 지표입니다. 신뢰구간·그룹별 변화·회귀 예제는 전체 측정값에 포함됩니다.</p>`;
    }else if(s.kind==='multiple_choice'){
      const before=r.baseline?.aggregate||{},after=r.current?.aggregate||{},diff=r.difference?.aggregate||{};
      html+=`<div class="table-wrap"><table><thead><tr><th>정답률</th><th class="numeric">원본</th><th class="numeric">현재</th><th class="numeric">변화</th></tr></thead><tbody>${['accuracy','accuracy_sum','accuracy_char','accuracy_token'].map(key=>`<tr><td>${esc(key)}</td><td class="numeric">${number(before[key])}</td><td class="numeric">${number(after[key])}</td><td class="numeric">${number(after[key]-before[key])}</td></tr>`).join('')}</tbody></table></div>${metricTable({wins:diff.wins,losses:diff.losses,flips:diff.flips,examples:after.examples})}<p class="info-note">선택지의 조건부 로그확률 합·문자당 평균·토큰당 평균을 구분합니다. 동점은 첫 선택지로 결정하며 개별 점수와 신뢰구간은 전체 측정값에 있습니다.</p>`;
    }else if(s.kind==='campaign'){
      const matrix=r.target_score_matrix||{columns:[],rows:[]};
      html+=`<div class="callout ${r.accepted?'neutral':'warning'}"><p>${r.accepted?(r.audit_gate_enforced?'누적 보존 조건과 최종 감사를 통과한 편집안입니다.':'누적 보존 조건을 통과했습니다. 최종 감사는 기록만 했으며 승인 조건으로 사용하지 않았습니다.'):`누적 편집안을 거부했습니다. ${esc(r.rejection_reason||'승인 조건 미충족')}`}</p></div>${metricTable({accepted_steps:r.accepted_steps,rejected_steps:r.rejected_steps,proposed_coordinates:r.changes?.length??0,worst_audit_change:r.audit_report?.worst_example_change})}<h3>누적 편집 후 이전 목표 점수</h3><div class="table-wrap"><table><thead><tr><th>측정 시점</th>${matrix.columns.map(c=>`<th class="numeric">${esc(c.id)}</th>`).join('')}</tr></thead><tbody>${matrix.rows.map(row=>`<tr><td>${esc(row.after_step_id||'시작 상태')}</td>${row.scores.map(score=>`<td class="numeric">${number(score)}</td>`).join('')}</tr>`).join('')}</tbody></table></div><p class="info-note">이전 목표와 보존 예제는 반복 검사에 사용됩니다. 최종 감사 데이터는 순서와 설정을 고정한 캠페인의 마지막에만 평가합니다.</p><button class="primary form-action" data-action="research-apply" ${!r.accepted||stale||r.applied?'disabled':''}>${r.applied?'적용됨':stale?'모델 변경됨 · 새 실험 필요':'누적 편집안을 한 번에 적용'}</button>`;
    }else if(s.kind==='guarded_optimize'){
      html+=`<div class="callout ${r.accepted?'neutral':'warning'}"><p>${r.accepted?'지정한 목표·보존·독립 검사 조건을 통과했습니다.':`편집안을 거부했습니다. ${esc(r.rejection_reason||'보존 조건을 통과하지 못했습니다.')}`}</p></div>`;
      html+=metricTable({changed_parameters:r.changes?.length??0,target_gain:r.target_report?.change,worst_preserve_change:r.preserve_report?.worst_example_change,worst_holdout_change:r.holdout_report?.worst_example_change});
      html+=`<button class="primary form-action" data-action="research-apply" ${!r.accepted||stale||r.applied?'disabled':''}>${r.applied?'적용됨':stale?'모델 변경됨 · 새 실험 필요':'검사를 통과한 편집안 적용'}</button>`;
    }else if(s.kind==='activation_patch'){
      html+=metricTable({clean_score:r.clean_score,corrupted_score:r.corrupt_score,patched_score:r.patched_score,measured_effect:r.effect,normalized_recovery:r.normalized_recovery});
      html+='<p class="info-note">패칭 위치와 입력에 한정된 인과적 개입입니다. 회복률이 정의되지 않으면 —로 표시합니다.</p>';
    }else if(s.kind==='directional'){
      html+=metricTable({predicted_change:r.predicted_change,actual_change:r.actual_change,first_derivative:r.directional_derivative,second_derivative:r.directional_curvature,absolute_error:r.absolute_error});
      html+='<p class="info-note">수치 차분으로 얻은 유한한 스텝의 근사입니다. 자료형 반올림으로 방향이 달라지면 예측을 제공하지 않습니다.</p>';
    }else if(s.kind==='certificate'){
      html+=`<div class="callout ${r.certified?'neutral':'warning'}"><p>${r.certified?'지정한 선형 회로의 정확한 실수 연산 경계를 증명했습니다.':'지정한 경계에서 엄격한 1위 유지를 증명하지 못했습니다.'}</p></div><p class="info-note">고정한 활성화 한 개와 마지막 선형층의 실수 구간에 한정됩니다. 실제 부동소수점 모델 전체나 다른 입력의 보존을 보장하지 않습니다.</p>${metricTable({minimum_margin:r.minimum_margin_approx,winner:r.winner})}<p class="caption mono">정확한 유리수 margin: ${esc(r.minimum_margin_exact)}</p>`;
    }else if(s.kind==='profile'){
      html+=`<div class="table-wrap"><table><thead><tr><th>특징</th><th class="numeric">발견 평균 차이</th><th class="numeric">독립 평균 차이</th><th class="numeric">독립 제거 효과</th></tr></thead><tbody>${(r.candidates||[]).map(c=>`<tr><td>${c.feature}</td><td class="numeric">${number(c.discovery?.mean_difference)}</td><td class="numeric">${number(c.holdout?.mean_difference)}</td><td class="numeric">${number(c.zero_ablation?.holdout?.mean_score_change)}</td></tr>`).join('')}</tbody></table></div><p class="info-note">발견 데이터의 활성화 차이와 독립 데이터의 실제 제거 효과를 구분해 읽으세요. 특징의 의미는 아직 가설입니다.</p>`;
    }else if(s.kind==='sae_train'||s.kind==='sae_import'){
      const external=r.manifest?.schema==='nwl-external-sae-v1';
      html+=`<div class="callout neutral"><p>${external?'외부 SAE를 현재 모델과 모듈에 연결했습니다. 원래 학습 모델·활성화와의 동등성은 확인되지 않았습니다.':'희소 자동인코더를 실제로 학습·평가했습니다. 특징 번호에 의미가 자동으로 검증된 것은 아닙니다.'}</p></div>${r.artifact_id?`<div class="export-actions"><a class="button-link" href="/api/sae/${esc(r.artifact_id)}/nwl_sae.json" download>메타데이터 저장</a><a class="button-link" href="/api/sae/${esc(r.artifact_id)}/sae.safetensors" download>SAE 가중치 저장</a>${external?`<a class="button-link" href="/api/sae/${esc(r.artifact_id)}/source_cfg.json" download>원본 설정 저장</a>`:''}</div>`:''}`;
      if(r.is_sae_holdout===false)html+=`<p class="info-note">${r.training_overlap_indices?.length||0}개 평가 입력이 SAE 학습 입력과 겹칩니다. 독립 평가가 아닙니다.</p>`;
      if(external)html+='<p class="info-note">외부 SAE의 학습 입력을 알 수 없어 평가 입력과의 중복 여부는 미확인입니다.</p>';
      if(r.holdout_reconstruction||r.reconstruction)html+=`<h3>${external?'재구성 지표 · 학습 중복 미확인':r.is_sae_holdout===false?'재구성 지표 · 학습 표본 중복':'독립 재구성 지표'}</h3>${metricTable(r.holdout_reconstruction||r.reconstruction)}<h3>모델 행동 변화</h3>${metricTable(r.holdout_behavior||r.behavior)}`;
      else html+='<p class="caption">저장한 SAE의 재구성과 특징 개입을 아래 평가 예제로 측정하세요.</p>';
    }
    return html+raw(r);
  }
  function formView(){
    let html='',note='';const f=s.fields;
    if(s.kind==='benchmark'){
      html=`${jsonField('dataset','데이터셋 · JSON 배열 또는 JSONL')}<div class="inline-actions"><label class="button-link">파일 불러오기<input type="file" id="research-dataset-file" accept=".json,.jsonl,application/json" hidden></label><button type="button" class="small" data-action="research-validate">분할·중복 검사</button></div><div class="form-row"><label>평가할 분할<select data-research-field="split">${['holdout','validation','edit'].map(v=>`<option ${f.split===v?'selected':''}>${v}</option>`).join('')}</select></label>${numeric('maxTokens','생성 최대 토큰',1,128,1)}</div>${numeric('bootstrap','Paired bootstrap 횟수',100,5000,1)}`;
      if(s.validation)html+=`<div class="callout neutral"><p>데이터 검증 완료 · SHA-256 ${esc(s.validation.dataset_sha256?.slice(0,12)||'')}</p></div>`;
      note='원본 체크포인트와 현재 누적 편집을 같은 데이터로 비교합니다. 예시 데이터는 데모 모델의 학습 문장과 겹칩니다. 실제 연구에는 별도 holdout 데이터를 넣으세요.';
    }else if(s.kind==='multiple_choice'){
      html=jsonField('choiceDataset','객관식 데이터 · prompt, choices, answer, split')+`<div class="inline-actions"><label class="button-link">파일 불러오기<input type="file" id="research-choice-file" accept=".json,.jsonl,application/json" hidden></label><button type="button" class="small" data-action="research-validate">분할·선택지 검사</button></div><div class="form-row"><label>주 평가 방식<select data-research-field="choiceNormalization">${[['sum','로그확률 합'],['char','문자당 평균'],['token','토큰당 평균']].map(([key,label])=>`<option value="${key}" ${s.fields.choiceNormalization===key?'selected':''}>${label}</option>`).join('')}</select></label><label>평가할 분할<select data-research-field="split">${['holdout','validation','edit'].map(key=>`<option ${s.fields.split===key?'selected':''}>${key}</option>`).join('')}</select></label></div>${numeric('bootstrap','Paired bootstrap 횟수',100,5000,1)}`;
      if(s.validation)html+=`<div class="callout neutral"><p>객관식 데이터 검증 완료 · ${esc(s.validation.dataset_sha256?.slice(0,12)||'')}</p></div>`;
      note='정답 번호는 0부터 시작합니다. 실제 연결 토큰화로 선택지 점수를 구합니다. 예시는 데모 학습 문장이며, 공개 ARC 파일은 CLI prepare-arc로 변환해 불러올 수 있습니다.';
    }else if(s.kind==='campaign'){
      html=jsonField('campaignPlan','순서가 고정된 편집 계획 · JSON')+`<div class="inline-actions"><label class="button-link">계획 파일 불러오기<input type="file" id="research-campaign-file" accept=".json,application/json" hidden></label><button type="button" class="small" data-action="research-validate">계획·데이터 분리 검사</button></div>`;
      if(s.validation)html+=`<div class="callout neutral"><p>캠페인 검증 완료 · ${esc(s.validation.plan_sha256?.slice(0,12)||'')}</p></div>`;
      note='데모용 두 단계 예시입니다. tensor와 데이터·허용 감소량을 현재 모델에 맞게 지정하세요. 순서대로 임시 편집하며 이전 목표와 누적 보존을 검사한 뒤 최종 감사를 한 번 수행합니다. 승인된 전체 편집안은 별도로 적용합니다.';
    }else if(s.kind==='guarded_optimize'){
      html=selection()+jsonField('targets','개선할 예제 · JSON')+jsonField('preserve','보존할 예제 · JSON')+jsonField('holdout','독립 검사 예제 · JSON')+`<div class="form-row">${numeric('step','최대 편집 스텝',0.000001,1)}${numeric('maxParameters','편집 좌표 상한',1,4096,1)}</div><div class="form-row">${numeric('preserveDrop','보존 예제별 허용 감소',0,100)}${numeric('holdoutDrop','독립 예제별 허용 감소',0,100)}</div>`;
      note='보존 예제에서 backtracking으로 후보를 고른 뒤 독립 검사셋을 한 번 평가합니다. 같은 holdout을 반복해 보며 설정을 고르면 독립성이 사라집니다. 검사를 통과한 제안만 적용할 수 있습니다.';
    }else if(s.kind==='activation_patch'){
      html=moduleField()+field('clean','정상 입력',{rows:2})+field('corrupt','대조 입력',{rows:2})+field('target','측정할 목표 문자열')+field('features','특징 좌표 · 쉼표 구분, 비우면 전체');
      note='각 입력의 마지막 프롬프트 토큰에서 정상 활성화를 대조 입력에 옮깁니다. 정답 토큰의 활성화는 복사하지 않습니다. API에서는 토큰 대응 위치를 명시할 수 있습니다.';
    }else if(s.kind==='profile'){
      html=moduleField()+jsonField('profile','대조 데이터 · label 0/1, split discovery/holdout');
      note='발견 데이터에서 후보를 정하고, 독립 데이터의 연관성과 실제 제거 효과를 각각 측정합니다. 사용자 라벨과의 관련성을 보여주며 의미 해독을 보장하지 않습니다.';
    }else if(s.kind==='sae_train'){
      html=moduleField()+jsonField('saeTrain','SAE 학습 예제 · JSON')+jsonField('saeHoldout','SAE 독립 평가 예제 · JSON')+`<div class="form-row">${numeric('saeFeatures','희소 특징 수',2,256,1)}${numeric('saeSteps','학습 스텝',1,1000,1)}</div>`;
      note='마지막 프롬프트 토큰의 활성화로 작은 ReLU SAE를 학습합니다. 독립 재구성 오차·희소성·모델 출력 변화를 함께 측정하며 모델 지문과 revision에 묶어 저장합니다.';
    }else if(s.kind==='sae_import'){
      html=moduleField()+field('saeSource','모델 폴더 안의 SAE 디렉터리')+field('saeSourceURL','출처 HTTPS URL')+field('saeRevision','고정된 출처 revision · 40/64자리 해시')+field('saeLicense','출처 라이선스')+field('clean','모듈 형태를 확인할 입력',{rows:2})+jsonField('saeHoldout','가져온 SAE로 평가할 예제 · JSON');
      note='로컬 cfg.json과 sae_weights.safetensors를 읽습니다. 명시적인 standard/ReLU·정규화 없음 설정만 지원하며 출처 정보와 파일 해시를 기록합니다. 외부 모델·hook의 동등성과 학습 입력 중복은 자동 검증되지 않습니다.';
    }else if(s.kind==='certificate'){
      html=`<div class="callout neutral"><p>내장 데모의 head.weight 전용 · 마지막 선형층의 고정 활성화</p></div>`+field('clean','관측할 프롬프트',{rows:2})+jsonField('certificateCoordinates','변경 가능한 [행, 열] 좌표 · JSON')+numeric('epsilon','각 좌표의 실수 구간 ±ε',0,1);
      note='관측한 활성화와 bias를 고정하고 지정한 가중치 구간 전체에서 1위 출력이 유지되는지 정확한 유리수로 검사합니다. 범용 모델 검증이나 부동소수점 실행 증명은 아닙니다.';
    }else if(s.kind==='directional'){
      html=selection()+jsonField('targets','측정할 예제 · JSON')+field('coordinates','좌표·방향 JSON · 비우면 현재 셀',{rows:4})+`<div class="form-row">${numeric('step','측정할 스텝',0.000001,1)}${numeric('probe','차분 탐침 스텝',0.000001,1)}</div>`;
      note='선택한 좌표만 임시로 바꾸어 방향별 민감도와 곡률을 계산합니다. 전체 텐서의 gradient를 만들지 않으며, 변경 후 값을 원래 자료형으로 반올림합니다.';
    }
    return `<form class="form-stack" data-research-form="run">${html}<button class="primary form-action" type="submit" ${s.pending?'disabled':''}>${s.pending?'요청 중…':'실험 실행'}</button></form><p class="info-note">${note}</p>`;
  }
  function saeEvaluation(){if(!['sae_train','sae_import'].includes(s.kind)||!s.artifacts.length)return '';const maxFeature=Math.max(0,(s.artifacts.find(a=>a.id===s.fields.artifact)?.manifest?.n_features||256)-1);return `<section class="panel mt"><div class="panel-head"><h2>저장한 SAE로 특징 개입</h2></div><div class="panel-body"><form class="form-stack" data-research-form="sae_evaluate"><label>SAE 아티팩트<select data-research-field="artifact">${s.artifacts.map(a=>`<option value="${esc(a.id)}" ${s.fields.artifact===a.id?'selected':''}>${esc(a.id.slice(0,12))}</option>`).join('')}</select></label><div class="form-row">${numeric('feature','특징 번호',0,maxFeature,1)}${numeric('featureScale','특징 배율 · 0이면 제거',-10,10)}</div><p class="caption">위 평가 예제에 적용합니다. 외부 SAE는 학습 중복 여부가 미확인입니다. 모델이나 revision이 다르면 실행을 거부합니다.</p><button type="submit" class="primary">재구성·특징 개입 측정</button></form></div></section>`;}
  function view(){return `<div class="research-intro"><span class="badge accent">RESEARCH v0.3</span><p>데이터 분리부터 인과적 개입까지, 재현 가능한 프로토콜로 실험하세요.</p><button class="small" data-action="research-load">모듈·자원 새로고침</button></div><div class="research-tabs" role="tablist" aria-label="연구 프로토콜">${Object.entries(labels).map(([key,label])=>`<button role="tab" aria-selected="${s.kind===key}" class="${s.kind===key?'active':''}" data-action="research-kind" data-kind="${key}">${label}</button>`).join('')}</div><div class="research-layout"><div><section class="panel"><div class="panel-head"><h2>${labels[s.kind]}</h2><span class="badge neutral">r${state.server.model.revision}</span></div><div class="panel-body">${formView()}</div></section>${saeEvaluation()}</div><div class="research-results"><section class="panel"><div class="panel-head"><h2>실험 작업</h2><span class="caption">순서대로 실행 · 취소 가능</span></div><div class="panel-body" id="research-jobs">${jobsView()}</div><p class="caption research-pad">취소는 현재 연산이 끝나고 임시 변경을 복구한 뒤 완료됩니다.</p></section><section class="panel mt"><div class="panel-head"><h2>측정 결과</h2></div><div class="panel-body" id="research-result">${resultView()}</div></section>${s.resource?`<details class="panel mt"><summary class="research-pad">실행 자원 추정 · 메모리 예산</summary><div class="panel-body">${raw(s.resource)}</div></details>`:''}</div></div>`;}
  async function poll(){
    clearTimeout(s.timer);
    try{
      const response=await api('/jobs');s.jobs=response.jobs.filter(j=>j.session_id===state.server.session_id);
      for(const j of s.jobs){
        if(!['queued','running'].includes(j.status)&&!s.seen.has(j.id)){
          let full;
          try{full=await api('/jobs/'+j.id);}
          catch(error){
            if(error.status!==404)throw error;
            s.seen.add(j.id);s.jobs=s.jobs.filter(job=>job.id!==j.id);continue;
          }
          const key=resultKey(full),existing=s.results[key];
          if(!existing||existing.created_at<=j.created_at)s.results[key]=full;
          s.seen.add(j.id);
          if(state.tab==='research')render();
          if(j.status==='succeeded'&&['sae_train','sae_import'].includes(j.kind)){
            s.fields.artifact=full.result.artifact_id;
            try{s.artifacts=(await api('/sae')).artifacts;}
            catch(error){toast('SAE 저장 결과를 표시했습니다. 목록을 새로고침하지 못했습니다. '+error.message,true);}
            if(state.tab==='research')render();
          }
        }
      }
      const container=document.querySelector('#research-jobs');if(container)container.innerHTML=jobsView();
      s.pollFailures=0;
      if(response.busy)s.timer=setTimeout(poll,700);
    }catch(error){
      s.pollFailures+=1;
      if(s.pollFailures<=5){
        if(s.pollFailures===1)toast('작업 상태 연결이 끊겨 다시 확인합니다. '+error.message,true);
        s.timer=setTimeout(poll,Math.min(500*2**s.pollFailures,10000));
      }else toast('작업 상태를 다시 확인하지 못했습니다. 연결을 확인한 뒤 페이지를 새로고침하세요. '+error.message,true);
    }
  }
  async function load(){
    const jobs=await api('/jobs');s.jobs=jobs.jobs.filter(j=>j.session_id===state.server.session_id);
    if(!jobs.busy){
      // Model metadata endpoints share the non-blocking runtime lock. Request
      // them in order so loading this page cannot conflict with itself.
      const results=[];
      for(const route of ['/modules','/resources','/sae']){
        try{results.push({status:'fulfilled',value:await api(route)});}
        catch(reason){results.push({status:'rejected',reason});}
      }
      if(results[0].status==='fulfilled'){s.modules=results[0].value.modules;if(!s.modules.some(m=>m.name===s.fields.module))s.fields.module=s.modules.find(m=>m.type==='Linear')?.name||s.modules[0]?.name||'';}
      if(results[1].status==='fulfilled')s.resource=results[1].value;
      if(results[2].status==='fulfilled'){s.artifacts=results[2].value.artifacts;if(!s.fields.artifact)s.fields.artifact=s.artifacts[0]?.id||'';}
      if(results[0].status==='rejected')toast(results[0].reason.message,true);
    }
    if(jobs.busy)s.timer=setTimeout(poll,300);
  }
  async function submit(kind='run'){
    if(s.pending)return;s.pending=true;
    try{
      const f=s.fields;let payload,jobKind=kind==='sae_evaluate'?kind:s.kind;
      if(jobKind==='multiple_choice')payload={dataset:f.choiceDataset,split:f.split,normalization:f.choiceNormalization,bootstrap_samples:Number(f.bootstrap),seed:1729};
      if(jobKind==='campaign')payload={plan:f.campaignPlan};
      if(jobKind==='sae_import')payload={source_path:f.saeSource,module:f.module,source_url:f.saeSourceURL,source_revision:f.saeRevision,license_id:f.saeLicense,probe_prompt:f.clean};
      if(jobKind==='benchmark')payload={dataset:f.dataset,split:f.split,max_new_tokens:Number(f.maxTokens),bootstrap_samples:Number(f.bootstrap),seed:1729};
      if(jobKind==='guarded_optimize')payload={target_examples:parsed('targets'),preserve_examples:parsed('preserve'),holdout_examples:parsed('holdout'),tensor:state.tensor,step_size:Number(f.step),max_parameters:Number(f.maxParameters),max_preserve_drop:Number(f.preserveDrop),max_holdout_drop:Number(f.holdoutDrop)};
      if(jobKind==='activation_patch')payload={clean_prompt:f.clean,corrupted_prompt:f.corrupt,target:f.target,module:f.module,features:arrayNumbers(f.features)};
      if(jobKind==='profile')payload={module:f.module,examples:parsed('profile'),top_k:6};
      if(jobKind==='sae_train')payload={module:f.module,train_examples:parsed('saeTrain'),holdout_examples:parsed('saeHoldout'),n_features:Number(f.saeFeatures),steps:Number(f.saeSteps),l1:0.01,seed:1729};
      if(jobKind==='sae_evaluate')payload={artifact_id:f.artifact,examples:parsed('saeHoldout'),feature_index:Number(f.feature),feature_scale:Number(f.featureScale)};
      if(jobKind==='certificate')payload={prompt:f.clean,coordinates:parsed('certificateCoordinates'),epsilon:Number(f.epsilon)};
      if(jobKind==='directional'){if(!state.selection&&!f.coordinates.trim())throw new Error('가중치 좌표를 선택하세요.');payload={examples:parsed('targets'),tensor:state.tensor,coordinates:f.coordinates.trim()?parsed('coordinates'):[{indices:state.selection.indices,direction:1}],step_size:Number(f.step),probe_size:Number(f.probe)};}
      const job=await api('/jobs',{kind:jobKind,payload,session_id:state.server.session_id,revision:state.server.model.revision});
      if(jobKind==='sae_evaluate')s.kind=s.artifacts.find(a=>a.id===f.artifact)?.manifest?.schema==='nwl-external-sae-v1'?'sae_import':'sae_train';
      s.jobs.unshift(job);render();toast('실험을 작업 목록에 추가했습니다.');s.timer=setTimeout(poll,200);
    }catch(error){toast(error.message,true);}finally{s.pending=false;if(state.tab==='research')render();}
  }
  async function handleAction(button){
    try{
      const action=button.dataset.action;
      if(action==='research-kind'){s.kind=button.dataset.kind;s.validation=null;render();}
      if(action==='research-load')await runAction('모듈·자원 정보 읽는 중…',async()=>{await load();render();});
      if(action==='research-validate'){const route=s.kind==='campaign'?'/campaigns/validate':s.kind==='multiple_choice'?'/datasets/validate-choices':'/datasets/validate';const body=s.kind==='campaign'?{plan:s.fields.campaignPlan}:{dataset:s.kind==='multiple_choice'?s.fields.choiceDataset:s.fields.dataset};s.validation=await api(route,body);render();toast('데이터 분할과 중복 검사를 통과했습니다.');}
      if(action==='research-cancel'){await api('/jobs/'+button.dataset.id+'/cancel',{});await poll();}
      if(action==='research-result'){const j=await api('/jobs/'+button.dataset.id);s.kind=resultKey(j);s.results[s.kind]=j;render();}
      if(action==='research-apply')await runAction('검증한 편집안 적용 중…',async()=>{const r=s.results[s.kind]?.result;if(!r?.accepted)throw new Error('검사를 통과한 편집안이 없습니다.');const outcome=await api('/proposals/apply',{experiment_id:r.experiment_id});r.applied=true;state.server.model=outcome.model;toast(outcome.journal_warning?'편집은 적용됐지만 실험 기록 저장을 확인하지 못했습니다. 패치를 내보내 보관하세요.':'검증한 편집안을 적용했습니다. 독립 평가로 누적 영향도 확인하세요.',Boolean(outcome.journal_warning));try{await refreshAfterEdit();}catch(error){render();throw new Error('편집은 적용됐지만 화면을 갱신하지 못했습니다. 다시 연결하세요. '+error.message);}});
    }catch(error){toast(error.message,true);}
  }
  function input(event){const el=event.target;if(el.dataset.researchField){s.fields[el.dataset.researchField]=el.value;if(['dataset','choiceDataset','campaignPlan'].includes(el.dataset.researchField))s.validation=null;}}
  async function change(event){input(event);const key={'research-dataset-file':'dataset','research-choice-file':'choiceDataset','research-campaign-file':'campaignPlan'}[event.target.id];if(!key)return;const file=event.target.files?.[0];if(!file)return;try{const limit=key==='campaignPlan'?262144:2*1024*1024;if(file.size>limit)throw new Error(key==='campaignPlan'?'계획 파일은 256 KiB 이하를 사용하세요.':'데이터셋은 2 MiB 이하를 사용하세요.');s.fields[key]=await file.text();s.validation=null;render();}catch(error){toast(error.message,true);}}
  function reset(){clearTimeout(s.timer);s.pollFailures=0;s.results={};s.jobs=[];s.modules=[];s.artifacts=[];s.resource=null;s.fields.artifact='';s.seen.clear();}
  return {view,load,submit,handleAction,input,change,reset};
};
