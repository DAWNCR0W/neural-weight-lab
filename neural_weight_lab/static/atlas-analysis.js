/* Present measured dose curves, comparisons and their evidence. */
window.NWLAtlasAnalysis = function ({esc, count, signed, magnitude, coordinate, list, option, button}) {
  const t = window.NWLI18n?.translator('atlas') ?? ((key, values = {}) =>
    key.replace(/\{(\w+)\}/g, (match, name) => String(values[name] ?? match)));
  const percent = fraction => Number.isFinite(fraction) ? magnitude(100 * fraction) + '%' : '—';
  const weightLabel = value => Number.isFinite(value) ? Number(value.toPrecision(7)).toString() : '—';
  const delta = value => `<span class="atlas-number ${value > 0 ? 'positive' : value < 0 ? 'negative' : 'muted'}">${signed(value)}</span>`;
  const method = kind => ({
    gradient: t("Gradient estimate"), first_order: t("Gradient estimate"), linear: t("Gradient estimate"),
    head: t("Analytic output layer"), analytic_head: t("Analytic output layer"), analytic: t("Analytic output layer"),
    curvature: t("Curvature estimate"), hessian: t("Curvature estimate"), second_order: t("Curvature estimate"),
    unused: t("Unused for this example"), measured: t("Direct measurement")
  }[kind] || String(kind || t("Atlas score")).replaceAll('_', ' '));
  const fromZero = points => [{fraction: 0, delta: 0, local_linear_delta: 0}, ...points];
  const selected = (items, key, fallback) => items.find(x => x.example_index === key) || items[fallback];

  function renderDose(panel, report) {
    const matching = list(report.weights).find(x => coordinate(x) === panel.address);
    const curves = list(matching?.curves);
    const curve = selected(curves, panel.example, 0);
    if (!curve) return `<p class="caption">${t("This measurement has no curve for the selected weight.")}</p>`;
    const example = selected(list(report.examples), curve.example_index, 0);
    const points = fromZero(list(curve.points));
    const index = Math.min(panel.point ?? points.length - 1, points.length - 1);
    const reversal = list(curve.reversals)[0];
    const zero = points.find(x => x.fraction === 1);
    const compute = report.execution?.compute_dtype || report.execution?.dtype;
    const tokenChanges = list(points[index].token_changes);
    return `<div class="atlas-dose-report">
      <div class="atlas-dose-heading"><div>
        <strong>${reversal ? t("Measured direction changed") : t("Measured response")}</strong>
        <p class="caption">${reversal ?
          t('The target score changed sign between {start} and {end} reduction.',
            {start:percent(reversal.start_fraction), end:percent(reversal.end_fraction)}) :
          t("Each point shows what happened when this weight was reduced toward zero.")}</p>
        </div>${compute ? `<span class="badge neutral">${esc(compute)}</span>` : ''}</div>
      <div class="atlas-curve-selectors">
      ${report.weights.length > 1 ? `<label>${t("Measured weight")}<select id="atlas-dose-weight">
        ${report.weights.map((w, i) => option(i, coordinate(w), report.weights.indexOf(matching))).join('')}
      </select></label>` : ''}
      ${curves.length > 1 ? `<label>${t("Curve example")}<select id="atlas-dose-example">
        ${curves.map(c => option(c.example_index,
          (selected(list(report.examples), c.example_index, 0)?.group || t("Example")) + ' · ' + (c.example_index + 1),
          curve.example_index)).join('')}</select></label>` :
        `<p class="caption">${t('Example {n}', {n:curve.example_index + 1})}${example?.group ? ' · ' + esc(example.group) : ''}</p>`}
      </div>
      ${example ? `<details data-disclosure="atlas-dose-example-evidence"><summary>${t("Prompt and target")}</summary>
        <p class="atlas-dose-prompt">${esc(example.prompt)}<mark>${esc(example.target)}</mark></p></details>` : ''}
      <figure class="atlas-dose-figure">
        <div class="atlas-dose-legend" aria-hidden="true"><span>${t("Direct measurement")}</span>
          ${points.some(p => p.fraction > 0 && Number.isFinite(p.local_linear_delta)) ? `<span>${t("Local linear estimate")}</span>` : ''}</div>
        <canvas id="atlas-dose-chart" class="atlas-dose-chart" aria-hidden="true"></canvas>
        <figcaption class="caption">${t('Weight reduction runs from left to right. Select a reduction to inspect its score.')}</figcaption>
      </figure>
      <label class="atlas-field">${t("Measured reduction")}<select id="atlas-dose-point">
        ${points.map((p, i) => option(i, percent(p.fraction) + (i === 0 ? ' · ' + t('original') : p.fraction === 1 ? ' · ' + t('weight removed') : ''), index)).join('')}
      </select></label>
      <div class="atlas-dose-metrics" aria-live="polite">
        <span>${t("Score change")}<strong>${delta(points[index].delta)}</strong></span>
        ${Number.isFinite(points[index].local_linear_delta) && points[index].fraction > 0 ?
          `<span>${t("Linear estimate")}<strong>${delta(points[index].local_linear_delta)}</strong></span>` : ''}
        <span>${t("Tested weight")}<strong class="atlas-number" title="${esc(points[index].tested_value ?? matching.value)}">
          ${weightLabel(points[index].tested_value ?? matching.value)}</strong></span>
      </div>
      ${points[index].fraction > 0 && points[index].changed === false ?
        `<p class="caption">${t("The weight value stayed the same at this execution precision.")}</p>` : ''}
      ${Number.isFinite(points[index].effective_fraction) && Math.abs(points[index].effective_fraction - points[index].fraction) > 1e-6 ?
        `<p class="caption">${t('Effective reduction after rounding {n}', {n:percent(points[index].effective_fraction)})}</p>` : ''}
      ${zero && Number.isFinite(curve.atlas_zero_delta) ? `<p class="atlas-comparison"><span>${esc(t('{method} if removed', {method:method(curve.atlas_method)}))}
        ${delta(curve.atlas_zero_delta)}</span><strong>${t('Measured {value}', {value:delta(zero.delta)})}</strong>
        ${report.summary?.same_precision === false ? `<span>${t("Cross-precision comparison")}</span>` : ''}</p>` : ''}
      ${renderPrevious(panel, report, curve, zero)}
      ${curve.largest_step ? `<p class="caption">${t('Largest measured step {start} to {end} reduction ({value}).', {
        start:percent(curve.largest_step.start_fraction), end:percent(curve.largest_step.end_fraction),
        value:signed(curve.largest_step.delta)
      })}</p>` : ''}
      <p class="caption">${t("Score changes are mean log probabilities per target token. Positive changes favor the target.")}</p>
      <details data-disclosure="atlas-dose-values"><summary>${t("All measured points")}</summary>
        <div class="table-wrap"><table class="atlas-dose-table"><thead><tr><th scope="col">${t("Reduction")}</th>
          <th scope="col">${t("Tested weight")}</th><th scope="col">${t("Score change")}</th><th scope="col">${t("Linear estimate")}</th></tr></thead>
          <tbody>${points.map((p, i) => `<tr><th scope="row">${percent(p.fraction)}</th>
          <td>${weightLabel(p.tested_value ?? (i === 0 ? matching.value : null))}</td><td>${delta(p.delta)}</td>
          <td>${delta(p.local_linear_delta)}</td></tr>`).join('')}</tbody></table></div></details>
      ${tokenChanges.length ? renderTokenChanges(tokenChanges) : ''}
      ${renderMeasuredBehavior(matching, report)}
      ${renderRunSummary(report)}
      ${renderPairs(report, curve.example_index)}
    </div>`;
  }

  function renderMeasuredBehavior(weight, report) {
    const groups = list(weight.summary?.behaviors);
    if (!groups.length || weight.curves.length <= 1) return '';
    const examples = new Map(list(report.examples).map(e => [e.example_index, e.group]));
    const peaks = new Map();
    for (const curve of weight.curves) {
      const end = list(curve.points).find(p => p.fraction === 1);
      const group = examples.get(curve.example_index);
      if (end && group) peaks.set(group, Math.max(peaks.get(group) || 0, Math.abs(end.delta)));
    }
    return `<details data-disclosure="atlas-dose-measured-behaviors"><summary>${t("Measured removal by behavior")}</summary>
      <div class="table-wrap"><table class="atlas-dose-table">
        <thead><tr><th scope="col">${t("Behavior")}</th><th scope="col">${t("Mean change")}</th><th scope="col">${t("Largest absolute change")}</th>
          <th scope="col">${t("Raised / lowered / neutral")}</th></tr></thead>
        <tbody>${groups.map(row => `<tr><th scope="row">${esc(row.group)}</th><td>${delta(row.mean_delta)}</td>
          <td>${magnitude(peaks.get(row.group))}</td><td>${count(row.positive)} / ${count(row.negative)} / ${count(row.neutral)}</td>
        </tr>`).join('')}</tbody></table></div>
    </details>`;
  }

  function renderPrevious(panel, report, curve, zero) {
    const previous = panel.previous;
    if (!zero || !previous || previous.execution?.compute_dtype === report.execution?.compute_dtype) return '';
    const matching = list(previous.weights).find(w => coordinate(w) === panel.address);
    const priorCurve = selected(list(matching?.curves), curve.example_index);
    const prior = list(priorCurve?.points).find(p => p.fraction === 1);
    if (!prior) return '';
    return `<div class="atlas-dose-metrics"><span>${esc(t('Previous removal · {dtype}', {dtype:previous.execution.compute_dtype}))}
      <strong>${delta(prior.delta)}</strong></span><span>${esc(t('Current removal · {dtype}', {dtype:report.execution.compute_dtype}))}
      <strong>${delta(zero.delta)}</strong></span></div>`;
  }

  function renderRunSummary(report) {
    const summary = report.summary;
    if (!summary || !Number.isFinite(summary.observations)) return '';
    const groups = list(summary.groups).map(row => ({...row, label: row.group}));
    const bands = report.sampling ? list(summary.bands).map(row => ({...row, label: t('Effect band · {value}', {value:row.magnitude})})) : [];
    return `<details data-disclosure="atlas-dose-run-summary"><summary>${t('Run summary ({n} measurements)', {n:count(summary.observations)})}</summary>
      ${report.sampling ? `<p class="caption">${t('Sampled {n} coordinates across layers, tensor families and effect sizes. The diagnostic sample describes these measurements.',
          {n:count(report.sampling.sample_size)})}</p>` : ''}
      <p class="caption">${t('{same} same direction · {opposite} opposite · {neutral} neutral · {flips} curves with a direction change',
        {same:count(summary.match), opposite:count(summary.reverse), neutral:count(summary.neutral), flips:count(summary.flips)})}</p>
      ${groups.length || bands.length ? `<div class="table-wrap"><table class="atlas-dose-table">
        <thead><tr><th scope="col">${t("Group")}</th><th scope="col">${t("Same")}</th><th scope="col">${t("Opposite")}</th>
          <th scope="col">${t("Neutral")}</th><th scope="col">${t("Mean abs. error")}</th></tr></thead>
        <tbody>${[...groups,...bands].map(row => `<tr><th scope="row">${esc(row.label)}</th>
          <td>${count(row.match)}</td><td>${count(row.reverse)}</td><td>${count(row.neutral)}</td>
          <td>${magnitude(row.mae)}</td></tr>`).join('')}</tbody></table></div>` : ''}
    </details>`;
  }

  function renderTokenChanges(changes) {
    return `<details data-disclosure="atlas-dose-tokens"><summary>${t('Largest changes in first-token probabilities ({n})', {n:count(changes.length)})}</summary>
      <div class="table-wrap"><table class="atlas-dose-table"><thead><tr>
        <th scope="col">${t("Token")}</th><th scope="col">${t("Probability before")}</th><th scope="col">${t("Probability after")}</th>
        <th scope="col">${t("Change in percentage points")}</th></tr></thead><tbody>${changes.map(t => `<tr>
        <th scope="row"><code>${esc(t.text != null ? JSON.stringify(t.text) : String(t.id ?? ''))}</code></th>
        <td>${percent(t.before)}</td><td>${percent(t.after)}</td>
        <td>${delta(Number.isFinite(t.delta) ? t.delta * 100 : null)}</td></tr>`).join('')}</tbody></table></div></details>`;
  }

  function renderPairs(report, exampleIndex) {
    const pairs = list(report.pairs).filter(pair => selected(list(pair.observations), exampleIndex) != null);
    if (!pairs.length) return '';
    return `<details data-disclosure="atlas-dose-pairs"><summary>${t("Joint removal and interaction")}</summary>
      <p class="caption">${t("Interaction is the measured joint change minus the sum of the two individual changes.")}</p>
      <ul class="atlas-run-log">${pairs.map(pair => {
        const members = list(pair.members).map(i => report.weights[i]).filter(Boolean);
        const result = selected(pair.observations, exampleIndex);
        return `<li class="atlas-pair-row"><div><strong>${t("Weights removed together")}</strong>
          ${members.map(w => `<code class="atlas-address">${esc(coordinate(w))}</code>`).join('')}</div>
          <div class="atlas-dose-metrics"><span>${t("Joint change")}<strong>${delta(result.joint_delta)}</strong></span>
            <span>${t("Interaction")}<strong>${delta(result.interaction)}</strong></span></div></li>`;
      }).join('')}</ul></details>`;
  }

  function attachChart(root, panel, report) {
    const canvas = root.querySelector('#atlas-dose-chart');
    const weight = list(report?.weights).find(x => coordinate(x) === panel.address);
    const curve = selected(list(weight?.curves), panel.example, 0);
    if (!canvas || !curve || typeof CanvasRenderingContext2D === 'undefined') return;
    const points = fromZero(list(curve.points));
    const active = points[Math.min(panel.point ?? points.length - 1, points.length - 1)];
    let plot;
    function draw() {
      const bounds = canvas.getBoundingClientRect();
      if (!bounds.width || !bounds.height) return;
      const ratio = Math.min(2, window.devicePixelRatio || 1);
      canvas.width = Math.round(bounds.width * ratio);
      canvas.height = Math.round(bounds.height * ratio);
      const ctx = canvas.getContext('2d');
      if (!ctx) return;
      ctx.scale(ratio, ratio);
      const styles = getComputedStyle(canvas);
      const color = name => styles.getPropertyValue('--' + name).trim();
      const width = bounds.width, height = bounds.height;
      const ys = points.flatMap(p => [p.delta, p.local_linear_delta]).filter(Number.isFinite);
      const low = Math.min(0, ...ys), high = Math.max(0, ...ys);
      const range = high - low || 1;
      const min = low - range * .1, max = high + range * .1;
      ctx.font = `${styles.getPropertyValue('--caption').trim() || '13px'} ui-monospace, monospace`;
      const ticks = [low, 0, high].filter((value, i, all) => all.indexOf(value) === i);
      const labels = ticks.map(tick => {
        const size = Math.abs(tick);
        return tick === 0 ? '0' : (tick < 0 ? '−' : '') +
          (size < .001 || size >= 1e4 ? size.toExponential(1) : String(Number(size.toPrecision(2))));
      });
      const left = Math.ceil(Math.max(25, ...labels.map(label => ctx.measureText(label).width))) + 14;
      const right = width - 21, top = 14, bottom = height - 24;
      if (right <= left) return;
      plot = {left, right};
      const x = value => left + value * (right - left);
      const y = value => bottom - (value - min) / (max - min) * (bottom - top);
      ctx.textBaseline = 'middle';
      for (const [index, tick] of ticks.entries()) {
        ctx.strokeStyle = color(tick === 0 ? 'field' : 'line');
        ctx.beginPath(); ctx.moveTo(left, y(tick)); ctx.lineTo(right, y(tick)); ctx.stroke();
        ctx.fillStyle = color('muted');
        ctx.textAlign = 'right';
        ctx.fillText(labels[index], left - 6, y(tick));
      }
      ctx.fillStyle = color('muted');
      ctx.textAlign = 'center';
      for (const fraction of [0, .25, .5, .75, 1]) {
        if (width < 280 && (fraction === .25 || fraction === .75)) continue;
        ctx.fillText(percent(fraction), x(fraction), height - 11);
      }
      ctx.strokeStyle = color('muted'); ctx.setLineDash([2, 4]);
      ctx.beginPath(); ctx.moveTo(x(active.fraction), top); ctx.lineTo(x(active.fraction), bottom); ctx.stroke();
      for (const [key, channel, dashed] of [['local_linear_delta', 'atlas-estimate-ink', true], ['delta', 'atlas-measured-ink', false]]) {
        const series = points.filter(p => Number.isFinite(p[key]));
        if (series.length < 2) continue;
        ctx.lineWidth = 2; ctx.strokeStyle = color(channel); ctx.fillStyle = color(channel);
        ctx.setLineDash(dashed ? [6, 5] : []); ctx.beginPath();
        series.forEach((p, i) => ctx[i ? 'lineTo' : 'moveTo'](x(p.fraction), y(p[key])));
        ctx.stroke();
        if (!dashed) for (const p of series) {
          ctx.beginPath();
          ctx.arc(x(p.fraction), y(p[key]), p === active ? 5 : 2.5, 0, 2 * Math.PI);
          ctx.fill();
        }
      }
    }
    canvas.addEventListener('click', event => {
      const selector = root.querySelector('#atlas-dose-point');
      if (!plot || !selector) return;
      const fraction = (event.clientX - canvas.getBoundingClientRect().left - plot.left) / (plot.right - plot.left);
      const nearest = points.reduce((best, point, i) =>
        Math.abs(point.fraction - fraction) < Math.abs(points[best].fraction - fraction) ? i : best, 0);
      selector.value = String(nearest);
      selector.dispatchEvent(new Event('change', {bubbles: true}));
    });
    draw();
    return draw;
  }
  return {renderDose, attachChart, method, delta};
};
