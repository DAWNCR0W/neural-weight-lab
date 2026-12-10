/** Recorded answer rendering: exact strings, legacy unknowns and partial evidence. */
import assert from 'node:assert/strict';
import fs from 'node:fs/promises';
import { Window } from 'happy-dom';

const window = new Window();
const source = await fs.readFile(new URL('../../neural_weight_lab/static/evaluation-ui.js', import.meta.url), 'utf8');
window.eval(source);
const esc = value => String(value).replace(/[&<>"']/g, char => ({'&':'&amp;','<':'&lt;','>':'&gt;','"':'&quot;',"'":'&#39;'}[char]));
const ui = window.NWLEvaluationUI({esc, number:value => typeof value === 'number' ? String(value) : '—'});
const rows = [
  {id:'tag', prompt:'  Prompt\n<safe>', target:' yes', answers:[' yes','YES'], completion:'  </pre><img src=x onerror="alert(1)">\n', generated_tokens:3, stop_reason:'length', metrics:{exact_match:0,normalized_exact_match:0}},
  {id:'legacy', prompt:'Other prompt', target:'no', answers:['no'], completion:'no', generated_tokens:1, metrics:{exact_match:1,normalized_exact_match:1}},
];
const current = [
  {...rows[0], completion:' yes', stop_reason:'stop_sequence', matched_stop:'\n', metrics:{exact_match:1,normalized_exact_match:1}},
  {...rows[1], completion:'', stop_reason:'eos', metrics:{exact_match:0,normalized_exact_match:0}},
];
const comparison = {baseline:{examples:rows},current:{examples:current}};

window.document.body.innerHTML = ui.answerReview(comparison) + ui.generationSummary(comparison);
assert.equal(window.document.querySelectorAll('.answer-example').length, 2);
assert.equal(window.document.querySelectorAll('.answer-stop').length, 4);
assert.equal(window.document.querySelectorAll('.answer-token-count').length, 4);
assert.equal(window.document.querySelector('.answer-output').textContent, rows[0].completion);
assert.equal(window.document.querySelectorAll('img, script').length, 0);
assert.match(window.document.body.textContent, /Unknown → EOS/);
assert.match(window.document.body.textContent, /Empty returned string/);
assert.match(window.document.querySelector('.answer-inputs').textContent, /\[\s*" yes",\s*"YES"\s*\]/);
const unknown = [...window.document.querySelectorAll('.generation-diagnostics tr')].find(row => row.firstElementChild.textContent === 'Termination unknown');
assert.equal(unknown.children[1].textContent, '1');
assert.equal(unknown.children[2].textContent, '0');
const capped = [...window.document.querySelectorAll('.generation-diagnostics tr')].find(row => row.firstElementChild.textContent === 'Matching answer at token limit');
assert.equal(capped.children[1].textContent, '0');

window.document.body.innerHTML = ui.answerReview({baseline:{examples:[rows[0]]}}) + ui.generationSummary({baseline:{examples:[rows[0]]}});
assert.match(window.document.querySelector('.answer-example > summary').textContent, /Partial measurement/);
assert.match(window.document.querySelectorAll('.answer-condition')[1].textContent, /Not measured/);
assert.doesNotMatch(window.document.querySelector('.answer-example > summary').textContent, /Regression/);
assert.equal(window.document.querySelector('.generation-diagnostics tbody tr').children[2].textContent, '—');

window.document.body.innerHTML = ui.generationSummary({baseline:{aggregate:{normalized_exact_match:1}}});
assert.ok(window.document.querySelector('.generation-unavailable'));
assert.equal(window.document.querySelectorAll('.generation-diagnostics').length, 0);

window.document.body.innerHTML = ui.suiteResult({status:'failed',aggregate:{baseline:1,current:1},
  generation_diagnostics:{baseline:{},current:{}},tasks:[{id:'partial',status:'failed',comparison:{baseline:{examples:[rows[0]]}}}]});
assert.equal(window.document.querySelectorAll('.suite-aggregate').length, 0);
assert.equal(window.document.querySelectorAll('.answer-review').length, 1);
assert.match(window.document.body.textContent, /no overall score is reported/);
assert.equal(window.document.querySelectorAll('.task-result-details').length, 1);

await window.happyDOM.close();
console.log('Generation diagnostic rendering: exact strings, legacy unknowns and partial evidence passed.');
