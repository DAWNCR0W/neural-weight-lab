window.NWLI18n.register('exact', {
  'Output formula': ['출력층 수식', '出力層の数式', '输出层公式', 'Fórmula de la capa de salida'],
  'Final-layer formula': ['마지막 층 수식', '最終層の数式', '最后一层公式', 'Fórmula de la última capa'],
  'Full forward': ['전체 순전파', 'モデル全体の順伝播', '完整前向传播', 'Pasada completa'],
  'Replay from changed layer': ['변경한 층부터 다시 실행', '変更した層から再実行', '从修改层重新运行', 'Reejecución desde la capa modificada'],
  'Independent batch': ['독립 개입 배치', '独立介入のバッチ', '独立干预批次', 'Lote de intervenciones independientes'],
  'Unchanged value': ['값이 바뀌지 않음', '値に変化なし', '数值未变', 'Valor sin cambios'],
  'Pending': ['대기 중', '測定待ち', '待测量', 'Pendiente'],
  'Exact evidence': ['정밀 분석 근거', '厳密解析の結果', '精确分析证据', 'Evidencia exacta'],
  'Other tensors': ['기타 텐서', 'その他のテンソル', '其他张量', 'Otros tensores'],
  'Layer {n}': ['{n}번 층', '層 {n}', '第 {n} 层', 'Capa {n}'],
  '{n} yr': ['{n}년', '{n} 年', '{n} 年', '{n} a'],
  '{n} d': ['{n}일', '{n} 日', '{n} 天', '{n} días'],
  '{n} hr': ['{n}시간', '{n} 時間', '{n} 小时', '{n} h'],
  '{n} min': ['{n}분', '{n} 分', '{n} 分钟', '{n} min'],
  '{n} sec': ['{n}초', '{n} 秒', '{n} 秒', '{n} s'],
  'Exact analysis': ['정밀 분석', '厳密解析', '精确分析', 'Análisis exacto'],
  'Find out how the model responds when one weight is set to zero. Use formulas where supported and run the model for the remaining weights.': [
    '가중치를 하나씩 0으로 바꿨을 때 모델의 반응을 확인합니다. 수식으로 계산할 수 있는 가중치는 수식을 적용하고, 나머지는 모델을 실행해 측정합니다.',
    '各重みを一つずつゼロにしたときのモデルの反応を調べます。対応する重みは数式で計算し、残りはモデルを実行して測定します。',
    '查看逐个将权重置零时模型的反应。支持公式的权重直接计算，其余权重通过运行模型测量。',
    'Explora cómo responde el modelo al poner un solo peso en cero. El cálculo usa fórmulas para los pesos compatibles y ejecuta el modelo para los demás.'
  ],
  'checkpoint weights': ['체크포인트 가중치', 'チェックポイントの重み', '检查点权重', 'pesos del punto de control'],
  'Full coverage': ['전체 분석 완료', '全件完了', '全部分析完成', 'Cobertura completa'],
  'Partial coverage': ['일부 분석 완료', '一部完了', '部分分析完成', 'Cobertura parcial'],
  'Ready to measure': ['측정 준비 완료', '測定を開始できます', '可以开始测量', 'Listo para medir'],
  'of {total} weight–example cases saved': ['건 저장 · 전체 가중치·예시 조합 {total}건', '件保存済み／全 {total} 件の重み・例の組み合わせ', '条已保存，共 {total} 个权重与示例组合', 'de {total} combinaciones de peso y ejemplo guardadas'],
  'Coverage across all weights and examples': ['전체 가중치와 예시의 분석 진행률', '全重み・全例の解析進捗', '全部权重和示例的分析进度', 'Cobertura de todos los pesos y ejemplos'],
  'Eligible weights': ['분석 대상 가중치', '対象の重み', '可分析的权重', 'Pesos que se pueden analizar'],
  'Examples': ['예시', '例', '示例', 'Ejemplos'],
  'Pending cases': ['대기 중인 조합', '未測定の組み合わせ', '待测组合', 'Casos pendientes'],
  'Stored evidence': ['저장된 근거', '保存済みの結果', '已保存的证据', 'Evidencia guardada'],
  'Last run': ['최근 실행', '前回の実行', '最近一次运行', 'Última ejecución'],
  '{rate} cases/sec': ['초당 {rate}건', '毎秒 {rate} 件', '每秒 {rate} 条', '{rate} casos/s'],
  'Execution on {device} with {dtype}.': ['{device}에서 {dtype} 정밀도로 실행합니다.', '{device} で {dtype} の精度で実行します。', '在 {device} 上以 {dtype} 精度运行。', 'Se ejecuta en {device} con precisión {dtype}.'],
  'the local device': ['로컬 장치', 'ローカルデバイス', '本地设备', 'el dispositivo local'],
  'checkpoint precision': ['체크포인트 기본', 'チェックポイントに準拠した', '检查点原生', 'del punto de control'],
  'Independent full forwards.': ['각 조합마다 독립적으로 전체 순전파를 실행합니다.', '各ケースで独立にモデル全体を順伝播します。', '每个组合独立执行完整前向传播。', 'Cada caso se evalúa con una pasada completa e independiente.'],
  'Uses exact formulas or runs the changed model.': ['정확한 수식을 적용하거나 가중치를 바꾼 모델을 실행합니다.', '厳密な数式を使うか、重みを変更したモデルを実行します。', '使用精确公式，或运行修改权重后的模型。', 'Usa fórmulas exactas o ejecuta el modelo con el peso modificado.'],
  'At the last run’s rate, about {time} remain. Formula and forward speeds can differ substantially.': [
    '최근 실행 속도로는 약 {time} 남았습니다. 수식 계산과 순전파의 속도는 크게 다를 수 있습니다.',
    '前回と同じ速度なら、残りは約 {time} です。数式による計算と順伝播では速度が大きく異なることがあります。',
    '按最近一次运行的速度估算，剩余约 {time}。公式计算和前向传播的速度可能相差很大。',
    'Al ritmo de la última ejecución, quedan unos {time}. La velocidad de las fórmulas y las pasadas del modelo puede variar considerablemente.'
  ],
  'Coverage by layer and method': ['층별·계산 방법별 진행률', '層と計算方法ごとの進捗', '按层和计算方法查看进度', 'Cobertura por capa y método'],
  'Full forward cross-checks {n} · Maximum absolute difference {error}': [
    '전체 순전파 교차 검증 {n}건 · 최대 절대 차이 {error}',
    '全体順伝播による照合 {n} 件 · 最大絶対差 {error}',
    '完整前向传播交叉验证 {n} 次 · 最大绝对差 {error}',
    '{n} verificaciones con pasada completa · Diferencia absoluta máxima de {error}'
  ],
  'Full coverage requires at least {size} for stored scores. Allow additional disk space for bookkeeping.': [
    '전체 점수를 저장하려면 최소 {size}가 필요합니다. 분석 기록을 위한 추가 디스크 공간도 확보하세요.',
    '全件のスコアの保存には最低 {size} が必要です。管理情報用のディスク容量も確保してください。',
    '保存全部分数至少需要 {size}。请预留额外的磁盘空间存放管理信息。',
    'Guardar todas las puntuaciones requiere al menos {size}. Reserva espacio adicional para los datos de seguimiento.'
  ],
  'Layer completion': ['층별 진행률', '層ごとの進捗', '各层完成进度', 'Progreso por capa'],
  'Coverage by example': ['예시별 진행률', '例ごとの進捗', '按示例查看进度', 'Cobertura por ejemplo'],
  'Example {n}': ['예시 {n}', '例 {n}', '示例 {n}', 'Ejemplo {n}'],
  'Excluded checkpoint storage': ['분석에서 제외한 체크포인트 항목', 'チェックポイント内の対象外データ', '未纳入分析的检查点数据', 'Datos del punto de control fuera del análisis'],
  'unsupported': ['지원하지 않음', '未対応', '暂不支持', 'Sin compatibilidad'],
  'Saved exact analyses': ['저장된 정밀 분석', '保存済みの厳密解析', '已保存的精确分析', 'Análisis exactos guardados'],
  'Choose an analysis': ['분석 선택', '解析を選択', '选择分析', 'Selecciona un análisis'],
  '{completion} saved': ['{completion} 저장', '{completion} 保存済み', '已保存 {completion}', '{completion} guardado'],
  'Refresh saved analyses': ['저장된 분석 새로 고침', '保存済みの解析を更新', '刷新已保存的分析', 'Actualizar análisis guardados'],
  'New exact analysis': ['새 정밀 분석', '新しい厳密解析', '新建精确分析', 'Nuevo análisis exacto'],
  'Search queued': ['검색 대기 중', '検索の順番待ち', '搜索已排队', 'Búsqueda en cola'],
  'Analysis queued': ['분석 대기 중', '解析の順番待ち', '分析已排队', 'Análisis en cola'],
  'Pausing': ['일시 중지 중', '一時停止の処理中', '正在暂停', 'Pausando'],
  'Searching saved evidence': ['저장된 근거 검색 중', '保存済みの結果を検索中', '正在搜索已保存的证据', 'Buscando en la evidencia guardada'],
  'Calculating exact effects': ['정확한 영향 계산 중', '影響を厳密に計算中', '正在精确计算影响', 'Calculando efectos exactos'],
  'Search stopped': ['검색 중지됨', '検索を停止しました', '搜索已停止', 'Búsqueda detenida'],
  'Analysis paused': ['분석 일시 중지됨', '解析を一時停止しました', '分析已暂停', 'Análisis pausado'],
  'Run interrupted': ['실행이 중단됨', '実行が中断されました', '运行已中断', 'Ejecución interrumpida'],
  'Search finished': ['검색 완료', '検索が完了しました', '搜索完成', 'Búsqueda finalizada'],
  'Run finished': ['실행 완료', '実行が完了しました', '运行完成', 'Ejecución finalizada'],
  'Output formulas': ['출력층 수식', '出力層の数式', '输出层公式', 'Fórmulas de la capa de salida'],
  'Final-layer formulas': ['마지막 층 수식', '最終層の数式', '最后一层公式', 'Fórmulas de la última capa'],
  'Model forwards': ['모델 순전파', 'モデルの順伝播', '模型前向传播', 'Pasadas del modelo'],
  'Selected weights': ['선택한 가중치', '選択した重み', '已选权重', 'Pesos seleccionados'],
  'The current calculation is finishing. Saved results stay available.': [
    '지금 계산하는 조합을 마무리하고 있습니다. 저장된 결과는 계속 볼 수 있습니다.',
    '実行中の計算を終えています。保存済みの結果はそのまま利用できます。',
    '正在完成当前计算。已保存的结果仍可查看。',
    'Está terminando el cálculo actual. Los resultados guardados siguen disponibles.'
  ],
  'Starts after the current model task completes.': [
    '현재 모델 작업이 끝나면 시작합니다.', '実行中のモデル処理が完了してから開始します。', '当前模型任务完成后开始。', 'Comienza cuando termine la tarea actual del modelo.'
  ],
  '{done} of {total} positions examined': ['좌표 {total}개 중 {done}개 확인', '{total} 個の座標のうち {done} 個を確認', '已检查 {done}/{total} 个坐标', '{done} de {total} coordenadas examinadas'],
  '{done} of {total} cases processed in this run': ['이번 실행에서 {total}건 중 {done}건 처리', '今回の実行で {total} 件のうち {done} 件を処理', '本次运行已处理 {done}/{total} 个组合', '{done} de {total} casos procesados en esta ejecución'],
  'Opening the checkpoint and preparing the work.': [
    '체크포인트를 열고 작업을 준비하고 있습니다.', 'チェックポイントを開き、処理を準備しています。', '正在打开检查点并准备任务。', 'Abriendo el punto de control y preparando la tarea.'
  ],
  'The process stopped. Check the settings and try again.': [
    '작업이 중단되었습니다. 설정을 확인하고 다시 시도하세요.', '処理が停止しました。設定を確認して再試行してください。', '任务已停止。请检查设置后重试。', 'El proceso se detuvo. Revisa los ajustes y vuelve a intentarlo.'
  ],
  'Search the saved evidence again at any time.': [
    '저장된 근거를 언제든 다시 검색할 수 있습니다.', '保存済みの結果はいつでも再検索できます。', '随时可以重新搜索已保存的证据。', 'Puedes volver a buscar en la evidencia guardada en cualquier momento.'
  ],
  'Saved cases stay available. Continue from the same analysis when ready.': [
    '저장된 조합을 계속 볼 수 있습니다. 준비되면 같은 분석에서 이어서 실행하세요.',
    '保存済みの結果はそのまま利用できます。準備ができたら同じ解析を続けてください。',
    '已保存的组合仍可查看。准备好后可继续同一项分析。',
    'Los casos guardados siguen disponibles. Puedes continuar el mismo análisis cuando quieras.'
  ],
  'Exact analysis job': ['정밀 분석 작업', '厳密解析ジョブ', '精确分析任务', 'Tarea de análisis exacto'],
  'Analysis status': ['분석 상태', '解析状況', '分析状态', 'Estado del análisis'],
  'Stop search': ['검색 중지', '検索を停止', '停止搜索', 'Detener búsqueda'],
  'Pause analysis': ['분석 일시 중지', '解析を一時停止', '暂停分析', 'Pausar análisis'],
  'Dismiss status': ['상태 알림 닫기', '状態表示を閉じる', '关闭状态提示', 'Cerrar estado'],
  'Reconnect': ['다시 연결', '再接続', '重新连接', 'Volver a conectar'],
  'Current run progress': ['현재 실행 진행률', '現在の実行の進捗', '当前运行进度', 'Progreso de la ejecución actual'],
  'About {time} remaining at the current forward speed.': [
    '현재 순전파 속도로 약 {time} 남았습니다.', '現在の順伝播の速度で、残りは約 {time} です。', '按当前前向传播速度，预计剩余约 {time}。', 'Quedan unos {time} al ritmo actual de las pasadas.'
  ],
  '{n} new cases saved.': ['새로 {n}건을 저장했습니다.', '新たに {n} 件を保存しました。', '已保存 {n} 个新组合。', 'Se guardaron {n} casos nuevos.'],
  '{n} full forward cross-checks recorded.': ['전체 순전파 교차 검증을 {n}건 기록했습니다.', '全体順伝播による照合を {n} 件記録しました。', '已记录 {n} 次完整前向传播交叉验证。', 'Se registraron {n} verificaciones con pasada completa.'],
  'All eligible cases are complete.': ['분석 대상 조합을 모두 처리했습니다.', '対象の組み合わせをすべて処理しました。', '所有可分析组合均已处理。', 'Se completaron todos los casos compatibles.'],
  'Continue this analysis to cover more weights.': ['이어서 실행하면 더 많은 가중치를 분석할 수 있습니다.', 'この解析を続けると、さらに多くの重みを計算できます。', '继续这项分析可以覆盖更多权重。', 'Continúa el análisis para cubrir más pesos.'],
  'Small run with a case limit': ['실행 건수 제한', '件数を指定して実行', '限制本次运行的组合数', 'Ejecución con límite de casos'],
  'Formula coverage': ['수식으로 계산할 수 있는 가중치', '数式で計算できる重み', '可用公式计算的权重', 'Pesos que admiten cálculo por fórmula'],
  'All eligible weights': ['분석 대상 가중치 전체', '対象の重みすべて', '全部可分析权重', 'Todos los pesos compatibles'],
  'Save a bounded chunk of work. One case is one weight on one example.': [
    '지정한 건수까지만 계산해 저장합니다. 1건은 가중치 하나를 예시 하나에서 분석하는 작업입니다.',
    '指定した件数まで計算して保存します。1 件は、一つの重みと一つの例の組み合わせです。',
    '计算并保存指定数量的组合。每个组合对应一个权重和一个示例。',
    'Calcula y guarda hasta el límite indicado. Un caso corresponde a un peso en un ejemplo.'
  ],
  'Calculate eligible effects by formula. Other cases stay available for a later run.': [
    '수식으로 구할 수 있는 영향만 계산합니다. 나머지 조합은 나중에 이어서 실행할 수 있습니다.',
    '数式を適用できる影響を計算します。残りの組み合わせは後で実行できます。',
    '用公式计算适用组合的影响，其余组合可以留待后续运行。',
    'Calcula por fórmula los efectos compatibles. Los demás casos quedan disponibles para otra ejecución.'
  ],
  'Process all eligible weights on the chosen examples. Large runs can be paused and resumed.': [
    '선택한 예시에서 분석 대상 가중치를 모두 처리합니다. 오래 걸리는 작업은 일시 중지하고 다시 시작할 수 있습니다.',
    '選択した例に対し、対象の重みをすべて処理します。時間がかかる場合は一時停止して再開できます。',
    '对所选示例处理全部可分析权重。大规模任务可以暂停并继续。',
    'Procesa todos los pesos compatibles con los ejemplos elegidos. Puedes pausar y reanudar las ejecuciones largas.'
  ],
  'Calculate the selected weights on each chosen example.': [
    '선택한 예시마다 선택한 가중치의 영향을 계산합니다.', '選択した各例について、選択した重みの影響を計算します。', '计算所选权重在每个选定示例中的影响。', 'Calcula el efecto de los pesos seleccionados en cada ejemplo elegido.'
  ],
  'Run scope': ['실행 범위', '実行範囲', '运行范围', 'Alcance de la ejecución'],
  'Maximum cases this run': ['이번 실행의 최대 조합 수', '今回実行する最大件数', '本次运行的最大组合数', 'Máximo de casos en esta ejecución'],
  'Model precision': ['모델 정밀도', 'モデルの精度', '模型精度', 'Precisión del modelo'],
  'FP32 reference': ['FP32 기준 정밀도', 'FP32 の参照精度', 'FP32 参考精度', 'FP32 de referencia'],
  'Checkpoint native': ['체크포인트 기본 정밀도', 'チェックポイントの元の精度', '检查点原生精度', 'Precisión nativa del punto de control'],
  'Server default': ['서버 기본값', 'サーバーの既定値', '服务器默认值', 'Valor predeterminado del servidor'],
  'Run settings': ['실행 설정', '実行設定', '运行设置', 'Ajustes de ejecución'],
  'Calculation method': ['계산 방법', '計算方法', '计算方法', 'Método de cálculo'],
  'Formulas and model replay': ['수식과 모델 재실행', '数式とモデルの再実行', '公式与模型重跑', 'Fórmulas y reejecución del modelo'],
  'Full model forward for every case': ['모든 조합에서 전체 순전파', '各ケースでモデル全体を順伝播', '每个组合执行完整前向传播', 'Pasada completa del modelo para cada caso'],
  'Independent variants per batch': ['배치당 독립 개입 수', 'バッチあたりの独立介入数', '每批独立干预数', 'Intervenciones independientes por lote'],
  'Cross-check every Nth coordinate': ['좌표 N개마다 교차 검증', 'N 座標ごとに照合', '每隔 N 个坐标交叉验证', 'Verificar cada N coordenadas'],
  'Example numbers': ['예시 번호', '例の番号', '示例编号', 'Números de los ejemplos'],
  'All examples': ['모든 예시', 'すべての例', '全部示例', 'Todos los ejemplos'],
  'Limit to a tensor': ['특정 텐서만 분석', 'テンソルで範囲を限定', '仅分析指定张量', 'Limitar a un tensor'],
  'Full checkpoint': ['체크포인트 전체', 'チェックポイント全体', '整个检查点', 'Punto de control completo'],
  'Start offset (inclusive)': ['시작 오프셋 (포함)', '開始オフセット（含む）', '起始偏移量（含）', 'Posición inicial (incluida)'],
  'End offset (exclusive)': ['끝 오프셋 (제외)', '終了オフセット（含まない）', '结束偏移量（不含）', 'Posición final (excluida)'],
  'End': ['끝', '末尾', '末尾', 'Final'],
  'Total workers': ['전체 작업자 수', 'ワーカーの総数', '工作进程总数', 'Número total de procesos'],
  'This worker’s number': ['이 작업자의 번호', 'このワーカーの番号', '此工作进程的编号', 'Número de este proceso'],
  'Enter example numbers as shown in the plan, separated by commas.': [
    '분석 계획에 표시된 예시 번호를 쉼표로 구분해 입력하세요.',
    '計画に表示された例の番号をコンマで区切って入力してください。',
    '输入计划中显示的示例编号，以英文逗号分隔。',
    'Introduce los números que aparecen en el plan, separados por comas.'
  ],
  'Offsets count from zero within the chosen tensor or across the checkpoint. Use matching run settings with different worker numbers to divide the range.': [
    '오프셋은 선택한 텐서 또는 체크포인트 전체의 0번부터 셉니다. 범위를 나누려면 실행 설정을 맞추고 작업자 번호만 다르게 지정하세요.',
    'オフセットは、選択したテンソル内またはチェックポイント全体で 0 から数えます。範囲を分割するには、実行設定を揃え、ワーカーごとに異なる番号を指定してください。',
    '偏移量从所选张量或整个检查点的第 0 个位置开始计数。使用相同的运行设置和不同的工作进程编号即可划分范围。',
    'Las posiciones empiezan en cero en el tensor elegido o en el punto de control completo. Usa los mismos ajustes y asigna un número distinto a cada proceso para repartir el intervalo.'
  ],
  'Cross-checks run the full model independently. Enter 0 to skip them. Larger batches use more memory and can have different rounding.': [
    '교차 검증은 각 조합에서 모델 전체를 따로 실행합니다. 건너뛰려면 0을 입력하세요. 배치 크기를 늘리면 메모리를 더 사용하고 반올림 결과가 달라질 수 있습니다.',
    '照合ではモデル全体を個別に実行します。省略するには 0 を入力してください。バッチを大きくするとメモリ使用量が増え、丸め結果が変わることがあります。',
    '交叉验证会独立运行整个模型。输入 0 可跳过。批次越大，内存占用越高，舍入结果也可能不同。',
    'Cada verificación ejecuta el modelo completo por separado. Introduce 0 para omitirlas. Los lotes grandes consumen más memoria y pueden producir diferencias de redondeo.'
  ],
  'Continue analysis': ['분석 이어서 실행', '解析を続ける', '继续分析', 'Continuar análisis'],
  'Plan an exact analysis': ['정밀 분석 계획', '厳密解析を設定', '配置精确分析', 'Configurar un análisis exacto'],
  'The analysis skips cases that are already saved.': [
    '이미 저장한 조합은 건너뜁니다.', '保存済みの組み合わせはスキップします。', '分析会跳过已保存的组合。', 'El análisis omite los casos ya guardados.'
  ],
  'Choose a prompt and a target continuation for every behavior you want to test.': [
    '확인할 행동마다 프롬프트와 목표 후속 텍스트를 정하세요.',
    '調べたい各動作について、プロンプトと目標の続きのテキストを指定してください。',
    '为每种要测试的行为设置提示词和目标续写文本。',
    'Elige un prompt y una continuación objetivo para cada comportamiento que quieras evaluar.'
  ],
  'Close plan': ['계획 닫기', '計画を閉じる', '关闭计划', 'Cerrar plan'],
  'Analysis name': ['분석 이름', '解析名', '分析名称', 'Nombre del análisis'],
  'Language and arithmetic': ['언어와 산술', '言語と算術', '语言与算术', 'Lenguaje y aritmética'],
  'Example preset': ['예시 모음', '例のプリセット', '示例预设', 'Conjunto de ejemplos'],
  'Choose examples': ['예시 선택', '例を選択', '选择示例', 'Selecciona ejemplos'],
  'Quick start (4 examples)': ['빠른 시작 (예시 4개)', 'クイックスタート（4 例）', '快速开始（4 个示例）', 'Inicio rápido (4 ejemplos)'],
  'Across abilities (25 examples)': ['여러 능력 (예시 25개)', '複数の能力（25 例）', '多项能力（25 个示例）', 'Distintas capacidades (25 ejemplos)'],
  'Behavior consistency (32 examples)': ['행동 일관성 (예시 32개)', '動作の一貫性（32 例）', '行为一致性（32 个示例）', 'Consistencia del comportamiento (32 ejemplos)'],
  'Tiny model (training examples)': ['소형 모델 (학습 예시)', '小型モデル（学習例）', '小型模型（训练示例）', 'Modelo pequeño (ejemplos de entrenamiento)'],
  'Use examples from {name}': ['{name}의 예시 가져오기', '{name} の例を使う', '使用 {name} 的示例', 'Usar ejemplos de {name}'],
  'Use examples from the estimate draft': ['추정 분석 초안에서 예시 가져오기', '推定の下書きから例を使う', '使用估算草稿中的示例', 'Usar ejemplos del borrador de estimación'],
  'Prompts and target continuations ({n})': ['프롬프트와 목표 후속 텍스트 ({n}개)', 'プロンプトと目標の続き（{n} 件）', '提示词和目标续写（{n} 个）', 'Prompts y continuaciones objetivo ({n})'],
  'Keep any leading space that belongs to the continuation.': [
    '이어서 나올 텍스트에 포함된 앞 공백은 그대로 두세요.', '続きのテキストに含まれる先頭の空白は残してください。', '请保留续写文本原有的前导空格。', 'Conserva los espacios iniciales que formen parte de la continuación.'
  ],
  'Preset rows are editable. Edit a specific row by opening it below.': [
    '예시 모음의 내용은 바꿀 수 있습니다. 아래에서 수정할 예시를 펼치세요.',
    'プリセットの例は編集できます。下にある編集したい例を開いてください。',
    '预设中的示例可以编辑。展开下面要修改的示例。',
    'Puedes editar los ejemplos del conjunto. Abre el que quieras cambiar.'
  ],
  'Add example': ['예시 추가', '例を追加', '添加示例', 'Añadir ejemplo'],
  'Import examples as JSON': ['JSON에서 예시 가져오기', 'JSON から例を読み込む', '从 JSON 导入示例', 'Importar ejemplos desde JSON'],
  'Selected weights ({n})': ['선택한 가중치 ({n}개)', '選択した重み（{n} 件）', '已选权重（{n} 个）', 'Pesos seleccionados ({n})'],
  'Each selected weight is zeroed in a separate intervention.': [
    '선택한 가중치를 개별 실험에서 하나씩 0으로 바꿉니다.', '選択した重みを別々の介入で一つずつゼロにします。', '在独立干预中逐个将所选权重置零。', 'Cada peso seleccionado se pone en cero en una intervención independiente.'
  ],
  'Start next run': ['다음 실행 시작', '次の実行を開始', '开始下一次运行', 'Iniciar próxima ejecución'],
  'Start exact analysis': ['정밀 분석 시작', '厳密解析を開始', '开始精确分析', 'Iniciar análisis exacto'],
  'Whole checkpoint coverage can require {n} cases and at least {size} before exclusions and storage overhead.': [
    '체크포인트 전체를 분석하려면 {n}건의 계산과 최소 {size}가 필요할 수 있습니다. 제외 범위와 저장에 드는 추가 공간은 반영하지 않은 값입니다.',
    'チェックポイント全体の解析には、除外項目や管理用データを考慮する前の時点で {n} 件の計算と最低 {size} が必要になることがあります。',
    '分析整个检查点可能需要处理 {n} 个组合并使用至少 {size}，尚未计入排除项及额外存储开销。',
    'Analizar todo el punto de control puede requerir {n} casos y al menos {size} de almacenamiento antes de aplicar exclusiones y contar el espacio adicional.'
  ],
  'Prompt': ['프롬프트', 'プロンプト', '提示词', 'Prompt'],
  'Target continuation': ['목표 후속 텍스트', '目標の続き', '目标续写', 'Continuación objetivo'],
  'Behavior': ['행동', '動作', '行为', 'Comportamiento'],
  '{field} {n}': ['{field} {n}', '{field} {n}', '{field} {n}', '{field} {n}'],
  'Remove example': ['예시 삭제', '例を削除', '删除示例', 'Quitar ejemplo'],
  'Saved examples ({n})': ['저장된 예시 ({n}개)', '保存済みの例（{n} 件）', '已保存的示例（{n} 个）', 'Ejemplos guardados ({n})'],
  'Empty prompt': ['빈 프롬프트', '空のプロンプト', '空提示词', 'Prompt vacío'],
  'Target': ['목표', '目標', '目标', 'Objetivo'],
  'Search exact evidence': ['정밀 분석 근거 검색', '厳密解析の結果を検索', '搜索精确证据', 'Buscar evidencia exacta'],
  'Find weights by the behaviors that change when you remove them. Coverage counts show how many weights have evidence for your filters.': [
    '가중치를 0으로 바꿨을 때 어떤 행동이 달라지는지 검색합니다. 선택한 조건에 필요한 근거가 확보된 가중치 수를 함께 표시합니다.',
    '重みをゼロにしたときに変わる動作から、その重みを探せます。選択した条件に必要な結果が揃っている重みの数も表示します。',
    '按权重置零后发生变化的行为搜索。覆盖数量显示有多少权重具备所选条件需要的证据。',
    'Encuentra pesos según los comportamientos que cambian al ponerlos en cero. La cobertura indica cuántos pesos tienen evidencia suficiente para los filtros seleccionados.'
  ],
  'Query or coordinate': ['검색어 또는 좌표', '検索語または座標', '查询词或坐标', 'Consulta o coordenada'],
  'Korean politeness while preserving addition': [
    '존댓말에 영향을 주면서 덧셈에는 영향이 적은 가중치', '検索語またはテンソル座標を入力', '输入查询词或张量坐标', 'Escribe una consulta o una coordenada del tensor'
  ],
  'Target behavior': ['대상 행동', '対象の動作', '目标行为', 'Comportamiento objetivo'],
  'From query or all behaviors': ['검색어에 맞는 행동 또는 전체', '検索語に合う動作、またはすべて', '查询匹配的行为或全部行为', 'Según la consulta o todos los comportamientos'],
  'Evidence source': ['근거 유형', '結果の種類', '证据来源', 'Fuente de evidencia'],
  'Use full checks first': ['전체 순전파 검증 우선', '全体順伝播の照合結果を優先', '优先使用完整前向验证', 'Priorizar las verificaciones completas'],
  'Original exact results': ['기존 정밀 분석 결과', '元の厳密解析結果', '原始精确分析结果', 'Resultados exactos originales'],
  'Formulas': ['수식 계산', '数式', '公式计算', 'Fórmulas'],
  'Model runs': ['모델 실행 결과', 'モデル実行結果', '模型运行结果', 'Ejecuciones del modelo'],
  'Cross-checked by full forward': ['전체 순전파로 교차 검증됨', '全体順伝播で照合済み', '已用完整前向传播交叉验证', 'Verificados con una pasada completa'],
  'Opposite signs in full replay': ['전체 순전파에서 부호가 달라짐', '全体順伝播で符号が逆になる結果', '完整前向重跑时符号反转', 'Signo opuesto en la reejecución completa'],
  'Zero change': ['변화량 0', '変化量ゼロ', '变化量为零', 'Sin cambio'],
  'Effect of removal': ['가중치 제거 효과', '重みをゼロにしたときの影響', '置零效果', 'Efecto de poner el peso en cero'],
  'Either direction': ['모든 방향', '方向を問わない', '不限方向', 'Cualquier dirección'],
  'Lowers target score': ['목표 점수 하락', '目標スコアが下がる', '降低目标分数', 'Reduce la puntuación objetivo'],
  'Raises target score': ['목표 점수 상승', '目標スコアが上がる', '提高目标分数', 'Aumenta la puntuación objetivo'],
  'Controls and search filters': ['보존 조건과 검색 필터', '維持条件と検索フィルター', '保留条件和搜索筛选', 'Condiciones de control y filtros de búsqueda'],
  'Keep behavior stable': ['유지할 행동', '維持する動作', '需要保持稳定的行为', 'Comportamiento que debe mantenerse estable'],
  'No control behavior': ['유지 조건 없음', '維持する動作なし', '不指定对照行为', 'Sin comportamiento de control'],
  'Largest allowed control change': ['유지할 행동의 최대 허용 변화량', '維持する動作に許容する最大変化量', '对照行为允许的最大变化量', 'Cambio máximo permitido en el control'],
  'Model layer': ['모델 층', 'モデルの層', '模型层', 'Capa del modelo'],
  'All layers': ['모든 층', 'すべての層', '全部层', 'Todas las capas'],
  'Tensor name': ['텐서 이름', 'テンソル名', '张量名称', 'Nombre del tensor'],
  'Minimum measured examples per target': ['대상 행동별 최소 측정 예시 수', '対象の動作ごとの最小測定例数', '每个目标行为的最少已测示例数', 'Mínimo de ejemplos medidos por objetivo'],
  'Minimum effect size': ['최소 영향 크기', '最小の影響量', '最小影响大小', 'Magnitud mínima del efecto'],
  'Minimum direction agreement (%)': ['최소 방향 일치율 (%)', '方向一致率の下限（%）', '最低方向一致率（%）', 'Coincidencia mínima de dirección (%)'],
  'Neutral tolerance': ['중립 허용 범위', '中立とみなす許容幅', '中性容差', 'Tolerancia para considerar un efecto neutro'],
  'The control limit applies to every selected example in that behavior. Changes within the neutral tolerance have no assigned direction.': [
    '최대 허용 변화량은 유지할 행동에 해당하는 모든 선택 예시에 적용됩니다. 중립 허용 범위 안의 변화는 방향을 표시하지 않습니다.',
    '維持の上限は、その動作に属する選択済みのすべての例に適用されます。中立の許容幅に収まる変化には方向を付けません。',
    '对照行为的变化上限适用于该行为下所有选定示例。中性容差以内的变化不分方向。',
    'El límite de control se aplica a todos los ejemplos seleccionados de ese comportamiento. Los cambios dentro de la tolerancia se consideran neutros.'
  ],
  'Pause the current run to search saved cases.': [
    '저장된 조합을 검색하려면 현재 실행을 일시 중지하세요.', '保存済みの結果を検索するには、現在の実行を一時停止してください。', '暂停当前运行后，即可搜索已保存的组合。', 'Pausa la ejecución actual para buscar en los casos guardados.'
  ],
  'Save at least one case to search.': [
    '검색하려면 분석 조합을 하나 이상 저장하세요.', '検索するには、少なくとも 1 件の結果を保存してください。', '至少保存一个组合后才能搜索。', 'Guarda al menos un caso para poder buscar.'
  ],
  '{found} of {total} eligible weights have enough evidence for this search.': [
    '분석 대상 가중치 {total}개 중 {found}개에 이 검색에 필요한 근거가 있습니다.',
    '対象の重み {total} 個のうち、この検索に必要な結果が揃っているのは {found} 個です。',
    '共 {total} 个可分析权重，其中 {found} 个具备本次搜索所需的证据。',
    '{found} de {total} pesos compatibles tienen evidencia suficiente para esta búsqueda.'
  ],
  'Matching weights': ['조건에 맞는 가중치', '条件に一致する重み', '匹配的权重', 'Pesos que coinciden'],
  '{n} matched.': ['{n}개가 일치했습니다.', '{n} 件が一致しました。', '{n} 个符合条件。', '{n} coincidencias.'],
  'Showing the top {n}.': ['상위 {n}개를 표시합니다.', '上位 {n} 件を表示しています。', '正在显示前 {n} 个。', 'Se muestran los {n} primeros.'],
  'No saved effects match the filters. Adjust the filters or choose another behavior.': [
    '저장된 영향 중 조건에 맞는 결과가 없습니다. 필터를 바꾸거나 다른 행동을 선택하세요.',
    'フィルターに一致する保存済みの結果がありません。条件を変えるか、別の動作を選んでください。',
    '已保存的影响没有符合当前条件的结果。请调整筛选条件或选择其他行为。',
    'Ningún efecto guardado coincide con los filtros. Ajusta los filtros o elige otro comportamiento.'
  ],
  'The selected examples need more evidence. Continue the analysis or widen the example or source filters.': [
    '선택한 예시의 근거가 부족합니다. 분석을 이어서 실행하거나 예시 또는 근거 유형의 필터를 넓혀 보세요.',
    '選択した例の結果が不足しています。解析を続けるか、例や結果の種類のフィルターを広げてください。',
    '所选示例的证据不足。请继续分析，或放宽示例或证据来源筛选。',
    'Los ejemplos seleccionados necesitan más evidencia. Continúa el análisis o amplía los filtros de ejemplos o fuentes.'
  ],
  'Paired full forward': ['대응하는 전체 순전파 실측', '対応する全体順伝播の測定値', '配对的完整前向传播结果', 'Pasada completa de verificación'],
  'Control · max {delta}': ['유지할 행동 · 최대 {delta}', '維持する動作 · 最大 {delta}', '对照 · 最大 {delta}', 'Control · máximo {delta}'],
  'Mean {delta}': ['평균 {delta}', '平均 {delta}', '均值 {delta}', 'Media de {delta}'],
  '{n} direction agreement': ['방향 일치율 {n}', '方向一致率 {n}', '方向一致率 {n}', '{n} de coincidencia en dirección'],
  '{done}/{total} examples': ['예시 {done}/{total}개', '例 {done}/{total} 件', '示例 {done}/{total} 个', '{done}/{total} ejemplos'],
  'Previous': ['이전', '前へ', '上一页', 'Anterior'],
  'Next': ['다음', '次へ', '下一页', 'Siguiente'],
  '{start}–{end} of {total}': ['{total}개 중 {start}–{end}', '全 {total} 件中 {start}–{end} 件', '第 {start}–{end} 条，共 {total} 条', '{start}–{end} de {total}'],
  'Inspect a weight': ['가중치 상세 보기', '重みの詳細を確認', '查看权重详情', 'Inspeccionar un peso'],
  'Zero-based indices': ['인덱스 (0부터 시작)', 'インデックス（0 始まり）', '索引（从 0 开始）', 'Índices desde cero'],
  'Look up weight': ['가중치 조회', '重みを照会', '查询权重', 'Consultar peso'],
  'Try in studio': ['스튜디오에서 실험', 'スタジオで試す', '在工作台中试验', 'Probar en el estudio'],
  'Open in Weights': ['가중치 탭에서 열기', '重みタブで開く', '在权重页打开', 'Abrir en Pesos'],
  'Reading stored evidence…': ['저장된 근거를 불러오는 중…', '保存済みの結果を読み込み中…', '正在读取已保存的证据…', 'Leyendo la evidencia guardada…'],
  'Change in mean log probability per target token after zeroing this weight.': [
    '이 가중치를 0으로 바꿨을 때 목표 토큰 하나당 평균 로그 확률의 변화입니다.',
    'この重みをゼロにしたときの、目標トークンあたりの平均対数確率の変化です。',
    '此权重置零后，每个目标词元的平均对数概率变化。',
    'Cambio en la probabilidad logarítmica media por token objetivo al poner este peso en cero.'
  ],
  'Measure this weight': ['이 가중치 측정', 'この重みを測定', '测量此权重', 'Medir este peso'],
  'Measure this weight on {n} pending examples': ['대기 중인 예시 {n}개에서 이 가중치 측정', '未測定の {n} 例でこの重みを測定', '在 {n} 个待测示例上测量此权重', 'Medir este peso en {n} ejemplos pendientes'],
  'Check with full model': ['전체 모델로 교차 검증', 'モデル全体で照合', '使用完整模型验证', 'Verificar con el modelo completo'],
  'Check with full model on {n} examples': ['예시 {n}개를 전체 모델로 교차 검증', '{n} 例をモデル全体で照合', '使用完整模型验证 {n} 个示例', 'Verificar con el modelo completo en {n} ejemplos'],
  'Enter a tensor and its indices to check an individual weight, including cases still pending.': [
    '텐서와 인덱스를 입력하면 가중치 하나의 상세 내용과 대기 중인 조합을 확인할 수 있습니다.',
    'テンソルとインデックスを入力すると、個々の重みの結果や未測定の組み合わせを確認できます。',
    '输入张量和索引，即可查看单个权重及尚未测量的组合。',
    'Introduce un tensor y sus índices para consultar un peso individual, incluidos los casos pendientes.'
  ],
  'Direction differs in full replay': ['전체 순전파의 영향 방향이 다름', '全体順伝播で影響の方向が異なります', '完整前向重跑中的方向不同', 'La dirección cambia al reejecutar el modelo completo'],
  'Direction': ['방향', '方向', '方向', 'Dirección'],
  'negative': ['감소', '減少', '下降', 'Disminuye'],
  'positive': ['증가', '増加', '上升', 'Aumenta'],
  'neutral': ['중립', '中立', '中性', 'Neutro'],
  'Absolute difference': ['절대 차이', '絶対差', '绝对差', 'Diferencia absoluta'],
  'Floating-point rounding can change the sign of scores near zero.': [
    '0에 가까운 값은 부동소수점 반올림으로 부호가 바뀔 수 있습니다.', 'ゼロに近いスコアは浮動小数点の丸めにより符号が変わる場合があります。', '接近零的分数可能因浮点舍入而改变符号。', 'El redondeo de coma flotante puede cambiar el signo de las puntuaciones cercanas a cero.'
  ],
  'Measure this example': ['이 예시 측정', 'この例を測定', '测量此示例', 'Medir este ejemplo'],
  'Dismiss': ['닫기', '閉じる', '关闭', 'Cerrar'],
  'Loading exact analyses…': ['정밀 분석을 불러오는 중…', '厳密解析を読み込み中…', '正在加载精确分析…', 'Cargando los análisis exactos…'],
  'Enter {field} between {min} and {max}.': [
    '{field}에 {min} 이상 {max} 이하의 값을 입력하세요.',
    '{field}には {min} 以上 {max} 以下の値を入力してください。',
    '请将{field}设为 {min} 到 {max} 之间的值。',
    'Introduce {field} entre {min} y {max}.'
  ],
  'an example number': ['예시 번호', '例の番号', '示例编号', 'un número de ejemplo'],
  'a weight index': ['가중치 인덱스', '重みのインデックス', '权重索引', 'un índice de peso'],
  'a case limit': ['최대 조합 수', '最大件数', '组合数上限', 'un límite de casos'],
  'a start offset': ['시작 오프셋', '開始オフセット', '起始偏移量', 'una posición inicial'],
  'an end offset': ['끝 오프셋', '終了オフセット', '结束偏移量', 'una posición final'],
  'a worker count': ['전체 작업자 수', 'ワーカー数', '工作进程总数', 'un número total de procesos'],
  'a worker number': ['작업자 번호', 'ワーカーの番号', '工作进程编号', 'un número de proceso'],
  'a batch size': ['배치 크기', 'バッチサイズ', '批次大小', 'un tamaño de lote'],
  'a cross-check interval': ['교차 검증 간격', '照合間隔', '交叉验证间隔', 'un intervalo de verificación'],
  'a neutral tolerance': ['중립 허용 범위', '中立の許容幅', '中性容差', 'una tolerancia para efectos neutros'],
  'a minimum effect': ['최소 영향 크기', '最小の影響量', '最小影响大小', 'una magnitud mínima del efecto'],
  'direction agreement': ['방향 일치율', '方向一致率', '方向一致率', 'un porcentaje de coincidencia en dirección'],
  'a minimum example count': ['최소 예시 수', '最小例数', '最少示例数', 'un mínimo de ejemplos'],
  'a control limit': ['최대 허용 변화량', '維持条件の上限', '对照行为的变化上限', 'un límite de cambio para el control'],
  'Separate example numbers with commas.': ['예시 번호를 쉼표로 구분하세요.', '例の番号はコンマで区切ってください。', '请用英文逗号分隔示例编号。', 'Separa los números de los ejemplos con comas.'],
  'Enter each example number once.': ['각 예시 번호는 한 번만 입력하세요.', '各例の番号は一度だけ入力してください。', '每个示例编号只能输入一次。', 'Introduce cada número de ejemplo una sola vez.'],
  'Enter the checkpoint tensor name.': ['체크포인트의 텐서 이름을 입력하세요.', 'チェックポイントのテンソル名を入力してください。', '请输入检查点中的张量名称。', 'Introduce el nombre del tensor del punto de control.'],
  'Separate zero-based weight indices with commas.': ['0부터 시작하는 가중치 인덱스를 쉼표로 구분하세요.', '0 始まりの重みのインデックスをコンマで区切ってください。', '请用英文逗号分隔从 0 开始的权重索引。', 'Separa con comas los índices de peso que empiezan en cero.'],
  'The end offset must be greater than the start offset.': ['끝 오프셋은 시작 오프셋보다 커야 합니다.', '終了オフセットは開始オフセットより大きくしてください。', '结束偏移量必须大于起始偏移量。', 'La posición final debe ser mayor que la inicial.'],
  'Enter an analysis name.': ['분석 이름을 입력하세요.', '解析名を入力してください。', '请输入分析名称。', 'Introduce un nombre para el análisis.'],
  'Add a behavior and target continuation to example {n}.': [
    '예시 {n}에 행동과 목표 후속 텍스트를 입력하세요.',
    '例 {n} に動作と目標の続きのテキストを入力してください。',
    '请为示例 {n} 填写行为和目标续写。',
    'Añade un comportamiento y una continuación objetivo al ejemplo {n}.'
  ],
  'Choose an examples file smaller than 4 MB.': ['4MB보다 작은 예시 파일을 선택하세요.', '4 MB 未満の例のファイルを選んでください。', '请选择小于 4 MB 的示例文件。', 'Selecciona un archivo de ejemplos de menos de 4 MB.'],
  'The examples file contains invalid JSON.': ['예시 파일의 JSON 형식이 올바르지 않습니다.', '例のファイルに無効な JSON が含まれています。', '示例文件包含无效的 JSON。', 'El archivo de ejemplos contiene JSON no válido.'],
  'Provide 1–128 examples with prompt, target and group fields.': [
    'prompt, target, group 항목이 있는 예시를 1~128개 제공하세요.',
    'prompt、target、group のある例を 1～128 件指定してください。',
    '请提供 1–128 个包含 prompt、target 和 group 字段的示例。',
    'Proporciona de 1 a 128 ejemplos con los campos prompt, target y group.'
  ],
  'Shorten each prompt and target to {n} tokens or fewer.': [
    '프롬프트와 목표 후속 텍스트를 합쳐 예시마다 {n}토큰 이하로 줄이세요.',
    '各例のプロンプトと目標テキストを合わせて {n} トークン以下にしてください。',
    '请将每个示例的提示词和目标续写缩短至合计不超过 {n} 个词元。',
    'Reduce la longitud combinada del prompt y la continuación objetivo a {n} tokens o menos por ejemplo.'
  ],
  'No unambiguous behavior named {name} in this atlas.': [
    '이 분석에서 행동 {name}을 하나로 특정할 수 없습니다.', 'この解析では {name} という動作を一つに特定できません。', '此分析中无法唯一确定名为 {name} 的行为。', 'No se pudo identificar un único comportamiento llamado {name} en este análisis.'
  ],
  'No control behavior matches {name}. Select its group or add examples.': [
    '{name}에 해당하는 유지 행동이 없습니다. 행동을 직접 선택하거나 예시를 추가하세요.',
    '{name} に一致する維持対象の動作がありません。グループを選ぶか、例を追加してください。',
    '找不到与 {name} 匹配的对照行为。请选择所属分组或添加示例。',
    'Ningún comportamiento de control coincide con {name}. Selecciona su grupo o añade ejemplos.'
  ],
  'Choose different target and control behaviors.': ['대상 행동과 유지할 행동을 서로 다르게 선택하세요.', '対象の動作と維持する動作には別の項目を選んでください。', '请选择不同的目标行为和对照行为。', 'Elige comportamientos distintos para el objetivo y el control.'],
  'Example index outside this scan.': ['이 분석의 예시 범위를 벗어났습니다.', 'この解析の例の範囲外です。', '示例索引超出本次分析范围。', 'El índice del ejemplo está fuera del análisis.'],
  'Example index outside this plan.': ['이 계획의 예시 범위를 벗어났습니다.', 'この計画の例の範囲外です。', '示例索引超出计划范围。', 'El índice del ejemplo está fuera del plan.'],
  'Layer is outside this scan.': ['이 분석에 해당 층이 없습니다.', 'この解析にその層は含まれていません。', '此分析未包含该层。', 'La capa no forma parte de este análisis.'],
  'Tensor is outside this scan.': ['이 분석에 해당 텐서가 없습니다.', 'この解析にそのテンソルは含まれていません。', '此分析未包含该张量。', 'El tensor no forma parte de este análisis.'],
  'Tensor is outside the executable model.': ['실행 가능한 모델에 해당 텐서가 없습니다.', '実行対象のモデルにそのテンソルは含まれていません。', '可执行模型未包含该张量。', 'El tensor no forma parte del modelo ejecutable.'],
  'Weight coordinates are outside this tensor.': ['가중치 좌표가 이 텐서의 범위를 벗어났습니다.', '重みの座標がこのテンソルの範囲外です。', '权重坐标超出此张量范围。', 'Las coordenadas del peso están fuera de este tensor.'],
  'Requested range is outside the scan layout.': ['요청한 범위가 이 분석의 좌표 범위를 벗어났습니다.', '指定した範囲がこの解析の座標範囲外です。', '请求的区间超出本次分析的坐标范围。', 'El intervalo solicitado está fuera de las coordenadas del análisis.'],
  'This worker has no coordinates. Use fewer workers.': [
    '이 작업자에 배정된 좌표가 없습니다. 전체 작업자 수를 줄이세요.',
    'このワーカーに割り当てられた座標がありません。ワーカー数を減らしてください。',
    '此工作进程未分配到坐标。请减少工作进程数。',
    'Este proceso no tiene coordenadas asignadas. Reduce el número de procesos.'
  ],
  'Choose at least one coordinate to measure.': ['측정할 좌표를 하나 이상 선택하세요.', '測定する座標を一つ以上選んでください。', '请至少选择一个要测量的坐标。', 'Selecciona al menos una coordenada para medir.'],
  'Enter zero-based indices separated by commas.': ['0부터 시작하는 인덱스를 쉼표로 구분해 입력하세요.', '0 始まりのインデックスをコンマで区切って入力してください。', '请输入从 0 开始的索引，并以英文逗号分隔。', 'Introduce índices que empiecen en cero separados por comas.'],
  'Neutral threshold must be finite and nonnegative.': ['중립 기준에는 0 이상의 유한한 값을 입력하세요.', '中立のしきい値は 0 以上の有限の値にしてください。', '中性阈值必须为非负有限值。', 'El umbral neutro debe ser finito y mayor o igual que cero.'],
  'Low disk space. Completed ranges are saved. Free space and continue.': [
    '디스크 공간이 부족합니다. 완료한 범위는 저장되었습니다. 공간을 확보한 뒤 분석을 이어서 실행하세요.',
    'ディスクの空き容量が不足しています。完了した範囲は保存済みです。容量を確保してから再開してください。',
    '磁盘空间不足。已完成的区间已保存。请释放空间后继续。',
    'Queda poco espacio en disco. Los intervalos completados están guardados. Libera espacio y continúa.'
  ],
  'Continue with the saved scan settings.': ['저장된 분석 설정으로 이어서 실행하세요.', '保存済みの解析設定を使って再開してください。', '请使用已保存的分析设置继续。', 'Continúa con los ajustes guardados del análisis.'],
  'Use the original device type, precision, software and tokenization to resume.': [
    '이어서 실행하려면 이전과 같은 장치 종류, 정밀도, 소프트웨어 및 토큰화 설정을 사용하세요.',
    '再開するには、元と同じデバイスの種類、精度、ソフトウェア、トークン化を使ってください。',
    '请使用与原分析相同的设备类型、精度、软件和分词方式继续。',
    'Para reanudar, usa el tipo de dispositivo, la precisión, el software y la tokenización originales.'
  ],
  'The tokenizer does not match this exact scan.': [
    '현재 토크나이저가 저장된 정밀 분석과 일치하지 않습니다.', '現在のトークナイザーが保存済みの厳密解析と一致しません。', '当前分词器与已保存的精确分析不一致。', 'El tokenizador actual no coincide con el de este análisis exacto.'
  ],
  'Exact scan does not match the checkpoint, metadata or edits.': [
    '저장된 정밀 분석이 현재 체크포인트, 메타데이터 또는 편집 내역과 일치하지 않습니다.',
    '保存済みの厳密解析が、現在のチェックポイント、メタデータ、編集内容と一致しません。',
    '已保存的精确分析与当前检查点、元数据或编辑记录不一致。',
    'El análisis exacto guardado no coincide con el punto de control, los metadatos o las ediciones actuales.'
  ],
  'Missing exact evidence database. Check the transferred scan.': [
    '정밀 분석 근거 데이터베이스가 없습니다. 옮긴 분석의 파일을 확인하세요.',
    '厳密解析の結果データベースがありません。転送した解析のファイルを確認してください。',
    '缺少精确分析的证据数据库。请检查传输的分析文件。',
    'Falta la base de datos de evidencia. Comprueba los archivos del análisis transferido.'
  ],
  'No exact scan with that identifier.': ['해당 식별자의 정밀 분석을 찾을 수 없습니다.', 'その ID の厳密解析が見つかりません。', '找不到该标识符对应的精确分析。', 'No se encontró un análisis exacto con ese identificador.'],
  'Cannot check a missing intervention.': ['먼저 이 가중치의 영향부터 측정하세요.', '先にこの介入の結果を測定してください。', '请先测量这次干预，再交叉验证。', 'Mide primero el efecto de esta intervención.'],
  'Saved measurement data is incomplete or changed.': [
    '저장된 측정 데이터가 불완전하거나 바뀌었습니다.', '保存済みの測定データが不完全か、変更されています。', '已保存的测量数据不完整或已更改。', 'Los datos de medición guardados están incompletos o cambiaron.'
  ],
  'Saved cross-check data is incomplete or changed.': [
    '저장된 교차 검증 데이터가 불완전하거나 바뀌었습니다.', '保存済みの照合データが不完全か、変更されています。', '已保存的交叉验证数据不完整或已更改。', 'Los datos de verificación guardados están incompletos o cambiaron.'
  ],
  'not an executable parameter': ['실행에 쓰이는 파라미터가 아님', '実行に使われるパラメーターではありません', '不是执行时使用的参数', 'Parámetro que no se usa en la ejecución'],
  'nonfloating or read only': ['부동소수점이 아니거나 읽기 전용', '非浮動小数点型または読み取り専用', '非浮点数或只读', 'Valor no flotante o de solo lectura'],
  'empty parameter': ['비어 있는 파라미터', '空のパラメーター', '空参数', 'Parámetro vacío'],
  'unsupported parameter layout': ['지원하지 않는 파라미터 구조', '未対応のパラメーター配置', '不支持的参数布局', 'Disposición de parámetros sin compatibilidad'],
  'overlapping parameter views': ['파라미터 저장 영역이 겹침', 'パラメーターのビューが重複', '参数视图重叠', 'Vistas de parámetros superpuestas'],
  'See what changes when you set a single weight to zero. Start with examples of the behavior you want to study.': [
    '가중치 하나를 0으로 바꿨을 때 달라지는 점을 확인합니다. 살펴볼 행동의 예시부터 준비하세요.',
    '重みを一つだけゼロにしたときの変化を調べます。まず調べたい動作の例を用意してください。',
    '查看单个权重置零后发生的变化。先准备想研究的行为示例。',
    'Mide qué cambia al poner un solo peso en cero. Empieza con ejemplos del comportamiento que quieras estudiar.'
  ],
  'Cancel queued analysis': ['대기 중인 분석 취소', '待機中の解析をキャンセル', '取消排队的分析', 'Cancelar análisis en cola'],
  'Choose an example preset or enter your own prompts and target continuations.': [
    '예시 모음을 선택하거나 프롬프트와 목표 후속 텍스트를 직접 입력하세요.',
    '例のプリセットを選ぶか、プロンプトと目標の続きのテキストを入力してください。',
    '请选择示例预设，或自行输入提示词和目标续写。',
    'Elige un conjunto de ejemplos o introduce tus propios prompts y continuaciones objetivo.'
  ],
  'Run preview': ['실행 규모 미리 보기', '実行規模の見積もり', '运行规模预览', 'Previsión de la ejecución'],
  'Formulas only': ['수식 계산만 실행', '数式による計算のみ', '仅用公式计算', 'Solo fórmulas'],
  'Maximum new cases': ['최대 신규 조합 수', '新規件数の上限', '新增组合数上限', 'Máximo de casos nuevos'],
  'Depends on selected tensor': ['선택한 텐서에 따라 달라짐', '選択するテンソルによって変わります', '取决于所选张量', 'Depende del tensor seleccionado'],
  'Raw score data': ['점수 데이터 예상 크기', 'スコアデータの見積容量', '分数数据估算大小', 'Espacio estimado para puntuaciones'],
  'Raw score data could exceed the available disk space ({size}). Use a smaller scope or free space before starting.': [
    '점수 데이터가 사용 가능한 디스크 공간({size})을 초과할 수 있습니다. 범위를 줄이거나 공간을 확보한 뒤 시작하세요.',
    'スコアデータがディスクの空き容量（{size}）を超える可能性があります。実行前に範囲を狭めるか、空き容量を確保してください。',
    '分数数据可能超出可用磁盘空间（{size}）。请缩小运行范围或释放空间后再开始。',
    'Las puntuaciones podrían superar el espacio libre en disco ({size}). Reduce el alcance o libera espacio antes de iniciar.'
  ],
  'Time depends on the model and examples. Use a small run to measure speed.': [
    '실행 시간은 모델과 예시에 따라 달라집니다. 작은 범위로 실행해 속도를 확인할 수 있습니다.',
    '所要時間はモデルと例によって変わります。まず少ない件数で実行速度を測れます。',
    '耗时取决于模型和示例。可以先运行少量组合测算速度。',
    'El tiempo depende del modelo y de los ejemplos. Ejecuta un conjunto pequeño para medir la velocidad.'
  ],
  'One case combines one weight and one example. Storage excludes bookkeeping.': [
    '한 조합은 가중치 하나와 예시 하나입니다. 추가 기록 공간은 예상 크기에 포함되지 않습니다.',
    '1 件は重み一つと例一つの組み合わせです。管理データ用の容量は別に必要です。',
    '每个组合对应一个权重和一个示例。估算大小不含管理数据。',
    'Cada caso combina un peso y un ejemplo. Los datos de seguimiento requieren espacio adicional.'
  ],
  'Full coverage budgets {size} for raw scores. Actual storage depends on the results and their indexes.': [
    '전체 점수 데이터는 {size}로 예상합니다. 실제 저장 크기는 결과와 인덱스에 따라 달라집니다.',
    '全件のスコアデータは {size} の見積もりです。実際の容量は結果やインデックスによって変わります。',
    '全部分数数据的估算大小为 {size}。实际存储占用取决于结果和索引。',
    'La cobertura completa prevé {size} para las puntuaciones. El espacio real depende de los resultados y sus índices.'
  ],
  'Cross-checks add full model passes within this run.': [
    '교차 검증을 위해 이번 실행에서 전체 모델을 추가로 실행합니다.',
    '照合のため、この実行ではモデル全体の追加順伝播が発生します。',
    '交叉验证会在本次运行中增加完整的模型前向传播。',
    'En esta ejecución, las verificaciones añaden pasadas completas del modelo.'
  ],
  'Save up to the chosen limit and continue later.': [
    '선택한 건수까지 저장한 뒤 나중에 이어서 실행할 수 있습니다.',
    '指定した件数まで保存し、後で続きを実行できます。',
    '保存到指定数量后，可以稍后继续。',
    'Guarda hasta el límite indicado y continúa más adelante.'
  ],
  'Search saved measurements by behavior, tensor, or coordinate.': [
    '저장한 결과를 행동, 텐서 또는 좌표로 검색합니다.',
    '保存済みの測定結果を、動作、テンソル、座標で検索できます。',
    '按行为、张量或坐标搜索已保存的结果。',
    'Busca en los resultados guardados por comportamiento, tensor o coordenada.'
  ],
  'Uses the full-model result when a paired check is available.': [
    '교차 검증을 한 조합은 전체 모델로 측정한 값을 사용합니다.',
    '全体モデルで照合済みの組み合わせには、その測定結果を使います。',
    '存在配对验证时，使用完整模型的测量结果。',
    'Usa el resultado del modelo completo cuando hay una verificación emparejada.'
  ],
  'Uses the first saved result for each weight and example.': [
    '가중치와 예시 조합별로 처음 저장된 결과를 사용합니다.',
    '重みと例の組み合わせごとに、最初に保存した結果を使います。',
    '使用每个权重与示例组合最初保存的结果。',
    'Usa el primer resultado guardado de cada combinación de peso y ejemplo.'
  ],
  'Searches results calculated using an exact formula.': [
    '정확한 수식으로 계산한 결과를 검색합니다.',
    '厳密な数式で計算した結果を検索します。',
    '搜索通过精确公式计算的结果。',
    'Busca resultados calculados con una fórmula exacta.'
  ],
  'Searches full forwards, layer replays, and independent batches.': [
    '전체 순전파, 변경한 층부터 재실행, 독립 개입 배치로 측정한 결과를 검색합니다.',
    '全体の順伝播、変更層からの再実行、独立介入のバッチによる測定結果を検索します。',
    '搜索完整前向传播、从修改层重跑和独立干预批次得到的结果。',
    'Busca resultados de pasadas completas, reejecuciones desde una capa y lotes independientes.'
  ],
  'Requires a paired full-model check on each included example.': [
    '검색에 포함할 각 예시에 대응하는 전체 모델 교차 검증이 필요합니다.',
    '検索対象に含める各例について、モデル全体での照合結果が必要です。',
    '纳入搜索的每个示例都必须有配对的完整模型验证。',
    'Exige una verificación con el modelo completo para cada ejemplo incluido.'
  ],
  'Shows paired results that point in opposite directions outside the neutral tolerance.': [
    '두 결과의 변화량이 모두 중립 허용 범위를 벗어나고, 부호가 반대인 조합을 찾습니다.',
    '中立の許容幅を超え、照合前後で変化の方向が逆になった組み合わせを表示します。',
    '显示两次结果都超出中性容差且方向相反的配对组合。',
    'Muestra pares con efectos en direcciones opuestas fuera de la tolerancia neutra.'
  ],
  'Finds recorded zero changes on the selected examples.': [
    '선택한 예시에서 변화량이 0으로 기록된 결과를 찾습니다.',
    '選択した例で変化量ゼロと記録された結果を探します。',
    '查找所选示例中记录的零变化结果。',
    'Busca cambios con valor cero registrados en los ejemplos seleccionados.'
  ],
  'Reset search filters': ['검색 필터 초기화', '検索フィルターをリセット', '重置搜索筛选', 'Restablecer filtros'],
  'Filters changed. Search again to update these results.': [
    '필터가 바뀌었습니다. 다시 검색하면 결과가 갱신됩니다.',
    'フィルターが変更されました。再検索すると結果が更新されます。',
    '筛选条件已更改。请重新搜索以更新结果。',
    'Los filtros cambiaron. Vuelve a buscar para actualizar los resultados.'
  ],
  'Review filters': ['필터 확인', 'フィルターを確認', '检查筛选条件', 'Revisar filtros'],
  'Use all saved evidence': ['저장된 근거 모두 사용', '保存済みの結果をすべて使う', '使用全部已保存证据', 'Usar toda la evidencia guardada'],
  'The signed score shows the strongest matching example. Open a weight to see what happened on each input.': [
    '부호가 붙은 점수는 조건에 맞는 예시 중 가장 큰 변화를 표시합니다. 가중치를 열면 입력별 결과를 확인할 수 있습니다.',
    '符号付きスコアは、条件に合った例での最大の変化を示します。重みを開くと入力ごとの結果を確認できます。',
    '带符号的分数展示匹配示例中最大的变化。打开权重可查看每个输入对应的结果。',
    'La puntuación con signo muestra el mayor cambio entre los ejemplos que coinciden. Abre un peso para ver el resultado de cada entrada.'
  ],
  '{n} paired checks': ['교차 검증 {n}건', '照合 {n} 件', '配对验证 {n} 次', '{n} verificaciones emparejadas'],
  '{done} of {total} examples have evidence': ['예시 {total}개 중 {done}개에 근거 있음', '全 {total} 例中 {done} 例に測定結果あり', '共 {total} 个示例，其中 {done} 个有证据', '{done} de {total} ejemplos con evidencia']
});
