/* Jump directly to a screen, named tensor, or scalar. Search is local and
   bounded on screen even for large checkpoints. Never search the tensor data. */
window.NWLFind = function ({state, icon, esc, entries, visit}) {
  const t = window.NWLI18n.translator('shell');
  const fold = value => String(value).normalize('NFKC').toLowerCase();
  let dialog, field, list, status, choices, active, session;
  function match(value) {
    const query = fold(value.trim());
    const terms = query.split(/\s+/);
    const results = entries(Boolean(query)).filter(item => {
      const text = fold([item.id,item.kind,item.key,item.label,item.hint,item.keywords].join(' '));
      return terms.every(term=>text.includes(term));
    });
    const order = item => {
      const labels = [item.key,item.label,item.kind || item.id].map(fold);
      if(labels.includes(query)) return 0;
      return labels.some(label=>label.startsWith(query)) ? 1 : 2;
    };
    if(query) results.sort((a,b)=>order(a)-order(b));
    if(!query || !state.server?.model) return results;
    const address = /^(.*?)\s*\[([^\]]*)\]$/.exec(value.trim());
    if(address) {
      const name = address[1].trim();
      const tensor = state.tensors.find(item=>item.name===name);
      const indices = address[2].trim() ? address[2].split(',').map(part=>/^\s*\d+\s*$/.test(part)?Number(part):NaN) : [];
      if (!tensor || tensor.shape.length!==indices.length ||
          indices.some((n,i)=>!Number.isSafeInteger(n) || n<0 || n>=tensor.shape[i])) return [];
      return [{icon:'target',label:`${name}[${indices.join(', ')}]`,hint:t('Open this weight'),weight:{tensor:name,indices}}];
    }
    // An exact name should win over partial matches and UI captions.
    const exact = state.tensors.find(item=>item.name===value.trim());
    const tensorEntry = item=>({icon:'grid',tensor:item.name,label:item.name,
      hint:[item.shape.length?item.shape.join(' × '):t('scalar'),item.dtype].join(' · ')});
    if(exact) results.unshift(tensorEntry(exact));
    for (const item of state.tensors) {
      if(results.length>=24) break;
      if(item===exact) continue;
      const name = fold(item.name);
      if(terms.every(term=>name.includes(term))) results.push(tensorEntry(item));
    }
    return results.slice(0,24);
  }
  function highlight(index) {
    const previous=list.children[active];
    previous?.setAttribute('aria-selected','false');
    active=index;
    const selected=list.children[active];
    selected?.setAttribute('aria-selected','true');
    if (selected) {
      field.setAttribute('aria-activedescendant',selected.id);
      selected.scrollIntoView?.({block:'nearest'});
    } else field.removeAttribute('aria-activedescendant');
  }
  function refresh() {
    choices = match(field.value);
    list.innerHTML=choices.map((item,i)=>`<li role="option" id="nwl-match-${i}" data-index="${i}" aria-selected="false">
      ${icon(item.icon)}<div><strong>${esc(item.label)}</strong><span>${esc(item.hint)}</span></div>${icon('arrow')}
    </li>`).join('');
    status.textContent = !choices.length ? t('No match. Check the spelling or the weight coordinates.') :
      choices.length===24 ? t('Showing the first 24 matches. Type more to narrow them down.') :
      t('Use the arrow keys to choose, then press Enter.');
    list.scrollTop=0;
    highlight(choices.length ? 0 : -1);
  }
  function choose(index) {
    const destination=choices[index];
    if(!destination || state.busy) return;
    if(state.server?.session_id!==session) {dialog.close();return;}
    dialog.close();
    visit(destination);
  }
  function open() {
    if(!state.server || state.busy || document.querySelector('dialog[open]'))return;
    // The native close event runs later. A second shortcut in the same
    // frame must not leave two search boxes with identical IDs.
    dialog?.remove();
    dialog=document.createElement('dialog');
    dialog.id='nwl-finder';
    dialog.setAttribute('aria-labelledby','nwl-find-title');
    dialog.innerHTML=`<header><h2 id="nwl-find-title">${t('Quick search')}</h2>
      <button type="button" class="ghost icon-button" aria-label="${esc(t('Close search'))}">${icon('cross')}</button></header>
      <div class="find-box">${icon('search')}<input id="nwl-find-input" role="combobox" aria-label="${esc(t('Quick search'))}"
        aria-autocomplete="list" aria-expanded="true" aria-controls="nwl-matches" autocomplete="off" spellcheck="false"
        placeholder="${esc(state.server.model?t('Search tools, tensors or coordinates'):t('Find a tool'))}"></div>
      <ul id="nwl-matches" role="listbox" aria-label="${esc(t('Search results'))}"></ul>
      <p role="status"></p>`;
    document.body.append(dialog);
    field=dialog.querySelector('input');
    list=dialog.querySelector('ul');
    status=dialog.querySelector('p');
    session=state.server?.session_id;
    field.addEventListener('input',refresh);
    field.addEventListener('keydown',event=>{
      if (event.isComposing || !choices.length || event.altKey || event.ctrlKey || event.metaKey) return;
      if(event.key==='Enter')choose(active);
      else if(event.key==='ArrowDown')highlight((active+1)%choices.length);
      else if(event.key==='ArrowUp')highlight((active+choices.length-1)%choices.length);
      else return;
      event.preventDefault();
    });
    list.addEventListener('click',event=>{
      const option=event.target.closest('[data-index]');
      if(option)choose(Number(option.dataset.index));
    });
    dialog.querySelector('button').onclick=()=>dialog.close();
    dialog.addEventListener('click',event=>{
      if (event.target!==dialog) return;
      const box=dialog.getBoundingClientRect();
      if(event.clientX<box.left || event.clientX>box.right || event.clientY<box.top || event.clientY>box.bottom) dialog.close();
    });
    dialog.addEventListener('close',event=>event.target.remove(),{once:true});
    dialog.showModal();
    field.focus();
    refresh();
  }
  document.addEventListener('keydown',event=>{
    if (event.defaultPrevented || event.isComposing || event.altKey || !(event.ctrlKey || event.metaKey) || event.key?.toLowerCase()!=='k')return;
    if(!state.server || state.busy || document.querySelector('dialog[open]'))return;
    event.preventDefault();
    open();
  });
  return {open};
};
