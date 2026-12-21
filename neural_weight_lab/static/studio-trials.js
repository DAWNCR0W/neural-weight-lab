/* Trial files describe measurements. Only the live server can issue an edit preview. */
window.NWLStudioTrials = (() => {
  const schema = 'nwl-studio-trial-v1';
  const maxBytes = 8 * 1024 * 1024;
  const index = value => Number.isSafeInteger(value) && value >= 0;
  const text = (str, max) => typeof str === 'string' && str.length <= max &&
    !/[\u0000\uD800-\uDFFF]/u.test(str);
  const line = (str, max) => text(str,max) && !/[\r\n]/.test(str);
  const require = valid => { if(!valid) throw new Error('Invalid trial file'); };

  function observation(record, target) {
    const entry = record?.target;
    require(index(record?.top?.token_id) && entry?.token_id === target && text(entry.token,8192) &&
      Number.isFinite(entry.probability) && entry.probability >= 0 && entry.probability <= 1);
    return {top: {token_id:record.top.token_id},
      target: {token_id:target, token:entry.token, probability:entry.probability}};
  }
  function parse(data) {
    // Accept v0.10 downloads and the standalone measured examples as well.
    require(data && (data.schema === undefined || data.schema === schema));
    const source = data.report === undefined && data.schema === undefined ? data : data.report;
    require(line(data.model,1024) && data.model.trim() && line(data.execution_dtype,64) &&
      data.execution_dtype && source?.method === 'full_model_replay');
    require(data.device === undefined || line(data.device,64));
    const {tensor, indices, target_id, current, value} = source;
    require(line(tensor,2048) && tensor && tensor.trim() === tensor && Array.isArray(indices) &&
      indices.length <= 32 && indices.every(index) && index(target_id) && Number.isFinite(value) && Number.isFinite(current));
    require(Array.isArray(source.contexts) && source.contexts.length >= 1 && source.contexts.length <= 8);
    const contexts = source.contexts.map(row => {
      require(line(row?.prompt,8192) && row.prompt.length > 0);
      return {prompt:row.prompt, before:observation(row.before,target_id), after:observation(row.after,target_id)};
    });
    const prompts = contexts.map(row => row.prompt);
    const target = contexts[0].before.target.token;
    require(contexts.every(row => row.before.target.token === target && row.after.target.token === target));
    if (source !== data) {
      require(Array.isArray(data.prompts) && data.prompts.length === prompts.length &&
        prompts.every((prompt,i) => prompt === data.prompts[i]));
    }
    // Copy the allowed fields explicitly. Historical previews, session and
    // trace identifiers, paths, extra measurements and actions stay in the file.
    return {model:data.model, execution_dtype:data.execution_dtype, device:data.device, prompts,
      target:line(target,2048)?target:'', report:{tensor,indices:[...indices],target_id,current,value,contexts}};
  }
  function settings(saved, runtime) {
    // Earlier measured examples record the precision policy, while Studio
    // downloads record the resolved compute dtype. Compare like with like.
    const policy = ['reference','native'].includes(saved.execution_dtype);
    const precision = policy ? runtime.execution_precision : runtime.compute_dtype;
    const device = value => value?.toLowerCase().replace(/^(mps|cuda):0$/,'$1');
    const previous = device(saved.device);
    const current = device(runtime.compatibility?.device);
    const describe = (dtype, name) => [dtype,name].filter(Boolean).join(' \xb7 ');
    return {
      saved:describe(saved.execution_dtype,previous),
      current:describe(runtime.compute_dtype || precision,current),
      changed:Boolean((precision && saved.execution_dtype !== precision) ||
        (previous && previous !== 'auto' && current && previous !== current))
    };
  }
  function compare(saved, report) {
    const old = saved.report;
    if (old.tensor !== report.tensor || old.target_id !== report.target_id ||
        old.indices.length !== report.indices.length || !old.indices.every((n,i)=>n===report.indices[i]) ||
        old.contexts.length !== report.contexts.length ||
        !old.contexts.every((r,i)=>r.prompt===report.contexts[i].prompt)) return null;
    let matching = 0, maxDifference = 0;
    for (const [i,row] of old.contexts.entries()) {
      const next = report.contexts[i];
      for (const phase of ['before','after']) {
        if(row[phase].top.token_id===next[phase].top.token_id) matching++;
        maxDifference=Math.max(maxDifference,Math.abs(row[phase].target.probability-next[phase].target.probability));
      }
    }
    return {matching, total:old.contexts.length*2, maxDifference,
      differentWeight:old.current!==report.current || old.value!==report.value};
  }
  return {schema,maxBytes,parse,settings,compare};
})();
