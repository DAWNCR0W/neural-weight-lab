/* Metadata-only UI choices. Scientific operations remain validated by the server. */
window.NWLWorkflow = {
  gradientEligibility(tensor, limit) {
    const count = Number(tensor?.count ?? tensor?.shape?.reduce((size, value) => size * value, 1));
    if (!tensor || tensor.editable === false) return {eligible:false,count,reason:'This tensor is read-only.'};
    if (!Number.isSafeInteger(limit) || limit < 1) return {eligible:false,count,reason:'Check model requirements to read the analysis limit.'};
    if (!Number.isSafeInteger(count) || count < 1) return {eligible:false,count,reason:'This tensor has no supported analysis coordinates.'};
    if (count > limit) return {eligible:false,count,reason:`${count.toLocaleString('en-US')} values exceeds the ${limit.toLocaleString('en-US')}-value gradient limit. It remains browsable; directional probes have separate limits.`};
    return {eligible:true,count,reason:'Fits the gradient tensor-size limit; this does not establish a useful edit direction.'};
  },
  chooseGradientTensor(tensors, selected, limit) {
    const eligible = tensors.filter(tensor => this.gradientEligibility(tensor, limit).eligible);
    return eligible.find(tensor => tensor.name === selected) || eligible.sort((a,b) => this.gradientEligibility(a,limit).count-this.gradientEligibility(b,limit).count || a.name.localeCompare(b.name))[0] || null;
  }
};
