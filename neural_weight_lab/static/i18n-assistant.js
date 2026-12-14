/* Assistant controls and workbench-facing errors. */
window.NWLI18n.register('assistant', {
  "Provider": [
    "제공업체",
    "プロバイダー",
    "服务提供商",
    "Proveedor"
  ],
  "Choose a provider": [
    "제공업체를 선택하세요",
    "プロバイダーを選択",
    "选择服务提供商",
    "Elige un proveedor"
  ],
  "{provider} (unavailable)": [
    "{provider} (사용할 수 없음)",
    "{provider}（利用不可）",
    "{provider}（不可用）",
    "{provider} (no disponible)"
  ],
  "Local OpenAI-compatible": [
    "로컬 OpenAI 호환 서비스",
    "OpenAI 互換のローカルサービス",
    "本地 OpenAI 兼容服务",
    "Servicio local compatible con OpenAI"
  ],
  "Assistant model": [
    "AI 모델",
    "アシスタントのモデル",
    "助手模型",
    "Modelo del asistente"
  ],
  "Provider default": [
    "제공업체 기본 모델",
    "プロバイダーの既定モデル",
    "提供商默认模型",
    "Modelo predeterminado del proveedor"
  ],
  "API key override (optional)": [
    "다른 API 키 사용 (선택)",
    "別の API キーを使用（任意）",
    "使用其他 API 密钥（可选）",
    "Usar otra clave de API (opcional)"
  ],
  "Provider API key": [
    "제공업체 API 키",
    "プロバイダーの API キー",
    "提供商的 API 密钥",
    "Clave de API del proveedor"
  ],
  "A server key is already configured.": [
    "서버에 API 키가 설정되어 있습니다.",
    "サーバーには API キーが設定されています。",
    "服务器已配置 API 密钥。",
    "El servidor ya tiene una clave configurada."
  ],
  "The key you enter is held in memory until you close this window or change providers.": [
    "입력한 키는 창을 닫거나 제공업체를 바꿀 때까지 메모리에만 보관됩니다.",
    "入力したキーは、このウィンドウを閉じるかプロバイダーを切り替えるまで、メモリにのみ保持されます。",
    "输入的密钥仅保存在内存中，关闭窗口或切换提供商时会清除。",
    "La clave se conserva en memoria hasta que cierres esta ventana o cambies de proveedor."
  ],
  "This provider runs at the local endpoint configured on the server.": [
    "서버에 설정된 로컬 주소에서 모델을 실행합니다.",
    "サーバーで設定されたローカルの接続先でモデルを実行します。",
    "此服务在服务器配置的本地地址上运行。",
    "Este proveedor funciona en la dirección local configurada en el servidor."
  ],
  "Run a model check in Weight Studio, then open AI explanation from that result.": [
    "가중치 스튜디오에서 모델을 실측한 뒤, 결과 화면에서 AI 설명을 여세요.",
    "重みスタジオでモデルを検証し、結果画面から AI による説明を開いてください。",
    "请先在权重工作台中运行模型验证，再从结果中打开 AI 解读。",
    "Verifica el modelo en el Estudio de pesos y abre la explicación con IA desde el resultado."
  ],
  "Measured result": [
    "실측 결과",
    "測定結果",
    "实测结果",
    "Resultado medido"
  ],
  "Include prompt, token and continuation text": [
    "입력 문장, 토큰, 이어쓰기 텍스트 포함",
    "プロンプト、トークン、続きのテキストを含める",
    "包含提示词、词元和续写文本",
    "Incluir el texto de la entrada, los tokens y la continuación"
  ],
  "By default, the assistant receives the coordinate and numeric results. Preview the request to see what will be shared.": [
    "기본으로 가중치 좌표와 수치 결과만 전달합니다. 무엇을 보낼지 요청 미리보기에서 확인하세요.",
    "既定では、アシスタントに重みの座標と数値結果を送ります。共有内容はリクエストのプレビューで確認できます。",
    "助手默认只接收权重坐标和数值结果。请预览请求，确认将要共享的内容。",
    "Por defecto, el asistente recibe la coordenada y los resultados numéricos. Previsualiza la solicitud para ver qué se compartirá."
  ],
  "What behavior do you want to test?": [
    "어떤 동작을 실험할까요?",
    "どのような挙動を検証しますか？",
    "你想验证什么行为？",
    "¿Qué comportamiento quieres probar?"
  ],
  "Example: Can a single weight make London outrank Paris on a France capital prompt while preserving an unrelated answer?": [
    "예를 들어 프랑스 수도를 묻는 입력에서 가중치 하나로 런던이 파리보다 먼저 나오게 하면서, 무관한 질문의 답을 유지할 수 있을까요?",
    "例：フランスの首都を尋ねたとき、重みを一つ変えるだけでロンドンをパリより上位にし、無関係な質問への答えも保てますか？",
    "例如，能否只改一个权重，让模型在回答法国首都时更倾向于伦敦而不是巴黎，同时保持无关问题的答案不变？",
    "Por ejemplo, ¿puede un solo peso hacer que Londres supere a París al preguntar por la capital de Francia y mantener intacta una respuesta sin relación?"
  ],
  "Review the request": [
    "전송할 요청 확인",
    "送信内容を確認",
    "检查将要发送的请求",
    "Revisar la solicitud"
  ],
  "External provider": [
    "외부 제공업체",
    "外部プロバイダー",
    "外部服务提供商",
    "Proveedor externo"
  ],
  "Local provider": [
    "로컬 제공업체",
    "ローカルプロバイダー",
    "本地服务",
    "Proveedor local"
  ],
  "Sending shares this payload with the provider and may use your API quota.": [
    "보내기를 누르면 요청 내용을 제공업체에 전달하며 API 사용량이 발생할 수 있습니다.",
    "送信するとリクエスト内容がプロバイダーに共有され、API の利用枠を消費する場合があります。",
    "发送后，请求内容将传给服务提供商，并可能消耗 API 配额。",
    "Al enviar la solicitud, se compartirán estos datos con el proveedor y es posible que se consuma parte de tu cuota de API."
  ],
  "Sending delivers this payload to the configured local endpoint.": [
    "실행을 누르면 설정한 로컬 주소로 요청 내용을 보냅니다.",
    "実行すると、設定済みのローカルの接続先にリクエスト内容を送信します。",
    "执行后，请求内容将发送到已配置的本地地址。",
    "Al ejecutar la solicitud, estos datos se enviarán a la dirección local configurada."
  ],
  "Exact request body": [
    "전송할 요청 본문",
    "実際に送信するリクエスト本文",
    "实际发送的请求正文",
    "Cuerpo exacto de la solicitud"
  ],
  "Sensitive-looking items masked by the server: {count}": [
    "서버에서 가린 민감정보 의심 항목 {count}개",
    "サーバーが伏せた機密情報の可能性がある項目：{count} 件",
    "服务器已遮盖疑似敏感的内容 {count} 项",
    "Elementos potencialmente sensibles ocultados por el servidor: {count}"
  ],
  "Send to provider": [
    "제공업체에 보내기",
    "プロバイダーに送信",
    "发送给服务提供商",
    "Enviar al proveedor"
  ],
  "Run on local provider": [
    "로컬 모델 실행",
    "ローカルで実行",
    "在本地服务上运行",
    "Ejecutar en el proveedor local"
  ],
  "Enter an API key above to send this request.": [
    "이 요청을 보내려면 위에 API 키를 입력하세요.",
    "リクエストを送信するには、上の欄に API キーを入力してください。",
    "请先在上方输入 API 密钥，再发送请求。",
    "Introduce arriba una clave de API para enviar esta solicitud."
  ],
  "Experiment draft": [
    "실험 초안",
    "実験の下書き",
    "实验草案",
    "Borrador del experimento"
  ],
  "AI explanation": [
    "AI 설명",
    "AI による説明",
    "AI 解读",
    "Explicación con IA"
  ],
  "Prompt": [
    "입력 문장",
    "プロンプト",
    "提示词",
    "Entrada"
  ],
  "Target continuation": [
    "목표 이어쓰기",
    "目標とする続き",
    "目标续写",
    "Continuación objetivo"
  ],
  "Comparison prompts": [
    "비교 문장",
    "比較用プロンプト",
    "对照提示词",
    "Entradas de comparación"
  ],
  "Design notes": [
    "실험 설계 메모",
    "実験設計メモ",
    "实验设计说明",
    "Notas de diseño"
  ],
  "Review draft in Weight Studio": [
    "가중치 스튜디오에서 초안 검토",
    "重みスタジオで下書きを確認",
    "在权重工作台查看草案",
    "Revisar el borrador en el Estudio de pesos"
  ],
  "Findings": [
    "관찰 내용",
    "確認できたこと",
    "观察结果",
    "Hallazgos"
  ],
  "Limits of the evidence": [
    "실측 근거의 한계",
    "測定から分かる範囲",
    "实测证据的局限",
    "Límites de la evidencia"
  ],
  "Explain this result": [
    "이 결과 설명",
    "この結果を説明する",
    "解读此结果",
    "Explicar este resultado"
  ],
  "Draft an experiment": [
    "실험 초안 만들기",
    "実験の下書きを作る",
    "起草实验",
    "Diseñar un experimento"
  ],
  "Close AI assistant": [
    "AI 도우미 닫기",
    "AI アシスタントを閉じる",
    "关闭 AI 助手",
    "Cerrar el asistente de IA"
  ],
  "Loading provider options…": [
    "제공업체 정보를 불러오는 중…",
    "プロバイダーの情報を読み込んでいます…",
    "正在加载服务提供商选项…",
    "Cargando proveedores disponibles…"
  ],
  "Retry provider options": [
    "제공업체 다시 불러오기",
    "プロバイダーの情報を再取得",
    "重新加载服务提供商选项",
    "Volver a cargar los proveedores"
  ],
  "Review another request": [
    "새 요청 미리보기",
    "新しいリクエストを確認",
    "预览新的请求",
    "Revisar otra solicitud"
  ],
  "Preview request": [
    "요청 미리보기",
    "リクエストをプレビュー",
    "预览请求",
    "Previsualizar la solicitud"
  ],
  "Preparing a preview on this server…": [
    "이 서버에서 미리보기를 준비하는 중…",
    "このサーバーでプレビューを作成しています…",
    "正在此服务器上生成预览…",
    "Preparando la vista previa en este servidor…"
  ],
  "Waiting for the assistant provider…": [
    "제공업체의 응답을 기다리는 중…",
    "プロバイダーの応答を待っています…",
    "正在等待服务提供商响应…",
    "Esperando la respuesta del proveedor…"
  ],
  "The language changed. Preview the request again.": [
    "표시 언어가 바뀌었습니다. 요청을 다시 미리보세요.",
    "言語が変更されました。リクエストをもう一度プレビューしてください。",
    "语言已更改。请重新预览请求。",
    "El idioma cambió. Vuelve a previsualizar la solicitud."
  ],
  "The assistant request failed.": [
    "AI 도우미 요청을 처리하지 못했습니다.",
    "AI アシスタントへのリクエストに失敗しました。",
    "AI 助手请求失败。",
    "Falló la solicitud al asistente."
  ],
  "The API key also appears in the request. Remove it from the goal, model name, or shared examples and preview again.": [
    "요청 내용에도 API 키가 들어 있습니다. 실험 목표, 모델 이름, 공유할 예시에서 키를 지운 뒤 요청을 다시 미리보세요.",
    "API キーがリクエスト内容にも含まれています。目的、モデル名、共有例からキーを削除し、もう一度プレビューしてください。",
    "请求内容也包含 API 密钥。请从实验目标、模型名称或共享示例中删除密钥，然后重新预览。",
    "La clave de API también aparece en la solicitud. Elimínala del objetivo, del nombre del modelo o de los ejemplos compartidos y vuelve a previsualizar la solicitud."
  ],
  "A Hugging Face token belongs in the model import form.": [
    "Hugging Face 토큰은 모델 가져오기 화면에 입력하세요.",
    "Hugging Face トークンは、モデルのインポートフォームに入力してください。",
    "请在模型导入表单中输入 Hugging Face 令牌。",
    "Introduce el token de Hugging Face en el formulario de importación de modelos."
  ],
  "Clear the API key before sending to the local provider.": [
    "로컬 모델을 실행하기 전에 API 키를 지우세요.",
    "ローカルプロバイダーに送信する前に、API キーを消去してください。",
    "向本地服务发送请求前，请清空 API 密钥。",
    "Borra la clave de API antes de enviar la solicitud al proveedor local."
  ],
  "Enter a key for the selected provider.": [
    "선택한 제공업체의 API 키를 입력하세요.",
    "選択したプロバイダーの API キーを入力してください。",
    "请输入所选服务提供商的 API 密钥。",
    "Introduce la clave del proveedor seleccionado."
  ],
  "Enter a valid model ID for the selected provider.": [
    "선택한 제공업체에서 사용할 수 있는 모델 ID를 입력하세요.",
    "選択したプロバイダーで有効なモデル ID を入力してください。",
    "请输入所选服务提供商支持的模型 ID。",
    "Introduce un ID de modelo válido para el proveedor seleccionado."
  ],
  "Provide a goal for the experiment design without measurement evidence.": [
    "실험 초안을 만들려면 실측 데이터 없이 실험 목표만 입력하세요.",
    "実験の下書きを作成するには、測定データを添えずに目的を入力してください。",
    "起草实验时，请仅提供实验目标，无需附带实测数据。",
    "Para diseñar el experimento, indica un objetivo sin adjuntar resultados medidos."
  ],
  "Provide the current experiment measurements to explain.": [
    "설명할 실험의 실측 결과를 선택하세요.",
    "説明する実験の測定結果を選んでください。",
    "请选择要解读的实验实测结果。",
    "Selecciona las mediciones del experimento que quieres explicar."
  ],
  "Run a weight experiment before asking the assistant to explain it.": [
    "AI 설명을 요청하기 전에 가중치 실험을 실행하세요.",
    "AI に説明を求める前に、重みの実験を実行してください。",
    "请先运行权重实验，再请求 AI 解读。",
    "Ejecuta un experimento con los pesos antes de pedir una explicación al asistente."
  ],
  "Set NWL_ASSISTANT_LOCAL_ORIGIN to an HTTP loopback address with an explicit port.": [
    "NWL_ASSISTANT_LOCAL_ORIGIN에 포트가 포함된 HTTP 루프백 주소를 설정하세요.",
    "NWL_ASSISTANT_LOCAL_ORIGIN に、ポート番号を明示した HTTP ループバックアドレスを設定してください。",
    "请将 NWL_ASSISTANT_LOCAL_ORIGIN 设置为带明确端口的 HTTP 环回地址。",
    "Configura NWL_ASSISTANT_LOCAL_ORIGIN con una dirección HTTP de bucle local y un puerto explícito."
  ],
  "The API key must use printable characters without spaces.": [
    "API 키는 공백 없이 화면에 표시할 수 있는 문자로 입력하세요.",
    "API キーには、空白を除く表示可能な文字のみ使用できます。",
    "API 密钥只能包含可打印字符，且不能有空格。",
    "La clave de API debe contener caracteres imprimibles y no llevar espacios."
  ],
  "Enter the {provider} API key or configure its workbench environment variable.": [
    "{provider} API 키를 입력하거나 해당 작업 공간 환경 변수를 설정하세요.",
    "{provider} の API キーを入力するか、ワークベンチの対応する環境変数を設定してください。",
    "请输入 {provider} 的 API 密钥，或为工作台配置对应的环境变量。",
    "Introduce la clave de API de {provider} o configura su variable de entorno en el entorno de trabajo."
  ],
  "Preview this exact assistant request again before sending.": [
    "전송 전에 현재 AI 요청을 다시 미리보세요.",
    "送信する前に、このリクエストの内容をもう一度プレビューしてください。",
    "发送前请重新预览当前请求的确切内容。",
    "Vuelve a previsualizar el contenido exacto de esta solicitud antes de enviarla."
  ],
  "Remove the API key from the request text, then preview again.": [
    "요청 텍스트에서 API 키를 지운 뒤 다시 미리보세요.",
    "リクエストのテキストから API キーを削除し、プレビューし直してください。",
    "请从请求文本中删除 API 密钥，然后重新预览。",
    "Quita la clave de API del texto de la solicitud y vuelve a previsualizarla."
  ],
  "Assistant requests must fit within 48,000 bytes.": [
    "AI 요청은 48,000바이트 이내여야 합니다.",
    "AI アシスタントへのリクエストは 48,000 バイト以内にしてください。",
    "AI 助手请求不得超过 48,000 字节。",
    "La solicitud al asistente debe ocupar como máximo 48 000 bytes."
  ],
  "Shorten the assistant input before sending it.": [
    "AI 도우미에 보낼 입력 내용을 줄인 뒤 다시 시도하세요.",
    "アシスタントへの入力を短くしてから、もう一度送信してください。",
    "请缩短输入内容，再向助手发送请求。",
    "Reduce el contenido que vas a enviar al asistente y vuelve a intentarlo."
  ],
  "Check the assistant request fields and their limits.": [
    "AI 요청의 입력 항목과 길이 제한을 확인하세요.",
    "アシスタントへのリクエスト項目と、入力の上限を確認してください。",
    "请检查助手请求的字段和取值限制。",
    "Comprueba los campos de la solicitud y sus límites."
  ],
  "The assistant provider reached a rate or usage limit.": [
    "제공업체의 요청 빈도 또는 사용량 한도에 도달했습니다.",
    "プロバイダーのリクエスト頻度または利用量の上限に達しました。",
    "已达到服务提供商的请求频率或用量上限。",
    "Se alcanzó el límite de frecuencia o de uso del proveedor."
  ],
  "The workbench already has two assistant requests running. Try again shortly.": [
    "AI 요청 2건을 이미 처리 중입니다. 잠시 후 다시 시도하세요.",
    "すでに 2 件のリクエストを処理しています。しばらくしてからやり直してください。",
    "工作台已有两个助手请求正在运行。请稍后再试。",
    "Ya hay dos solicitudes al asistente en curso. Vuelve a intentarlo en unos instantes."
  ],
  "The assistant provider did not accept the key or model access.": [
    "제공업체에서 API 키 또는 모델 접근 권한을 허용하지 않았습니다.",
    "プロバイダーが API キーまたはモデルへのアクセスを拒否しました。",
    "服务提供商拒绝了 API 密钥或模型访问请求。",
    "El proveedor rechazó la clave o el acceso al modelo."
  ],
  "The assistant provider did not return a complete answer.": [
    "제공업체에서 완전한 응답을 받지 못했습니다.",
    "プロバイダーから完全な回答が返されませんでした。",
    "服务提供商没有返回完整的回答。",
    "El proveedor devolvió una respuesta incompleta."
  ],
  "The assistant provider redirected the request. Check the configured provider.": [
    "제공업체가 요청을 다른 주소로 보냈습니다. 제공업체 설정을 확인하세요.",
    "プロバイダーがリクエストを別の接続先に転送しようとしました。設定を確認してください。",
    "服务提供商重定向了请求。请检查提供商配置。",
    "El proveedor redirigió la solicitud. Comprueba su configuración."
  ],
  "The assistant provider returned an empty experiment prompt.": [
    "제공업체가 실험 입력 문장을 비워 두었습니다.",
    "プロバイダーが空の実験用プロンプトを返しました。",
    "服务提供商返回了空的实验提示词。",
    "El proveedor devolvió una entrada de experimento vacía."
  ],
  "The assistant provider returned an unreadable response or could not be reached.": [
    "제공업체에 연결할 수 없거나 응답을 읽을 수 없습니다.",
    "プロバイダーに接続できないか、応答を読み取れませんでした。",
    "无法连接到服务提供商，或无法读取其响应。",
    "No se pudo contactar con el proveedor o su respuesta era ilegible."
  ],
  "The assistant provider returned too much data.": [
    "제공업체의 응답 데이터가 제한을 초과했습니다.",
    "プロバイダーの応答データが上限を超えました。",
    "服务提供商返回的数据超过大小限制。",
    "La respuesta del proveedor superó el límite de tamaño."
  ],
  "The assistant provider sent an answer outside the requested format.": [
    "제공업체의 응답이 요청한 형식과 다릅니다.",
    "プロバイダーからの回答が、指定した形式と一致しませんでした。",
    "服务提供商的回答不符合请求所需的格式。",
    "La respuesta del proveedor no tenía el formato solicitado."
  ],
  "The assistant provider returned HTTP {status}. Check the model and try again.": [
    "제공업체가 HTTP {status}로 응답했습니다. 모델 설정을 확인한 뒤 다시 시도하세요.",
    "プロバイダーから HTTP {status} が返されました。モデル設定を確認して、やり直してください。",
    "服务提供商返回了 HTTP {status}。请检查模型配置后重试。",
    "El proveedor devolvió HTTP {status}. Comprueba el modelo y vuelve a intentarlo."
  ],
  "The assistant request timed out. Check the provider and try again.": [
    "AI 응답을 기다리다 시간이 초과되었습니다. 제공업체 설정을 확인하고 다시 시도하세요.",
    "アシスタントへのリクエストがタイムアウトしました。プロバイダーを確認して、やり直してください。",
    "助手请求超时。请检查服务提供商后重试。",
    "Se agotó el tiempo de espera. Comprueba el proveedor y vuelve a intentarlo."
  ],
  "The server returned an unreadable response ({status}).": [
    "서버 응답을 읽을 수 없습니다 ({status}).",
    "サーバーからの応答を読み取れませんでした（{status}）。",
    "无法读取服务器响应（{status}）。",
    "La respuesta del servidor era ilegible ({status})."
  ],
  "Failed to fetch": [
    "작업 공간 서버에 연결할 수 없습니다.",
    "ワークベンチのサーバーに接続できませんでした。",
    "无法连接到工作台服务器。",
    "No se pudo conectar con el servidor del entorno de trabajo."
  ],
  "Choose a local service or a provider you have an API key for.": [
    "로컬 서비스나 API 키를 보유한 제공업체를 선택하세요.",
    "ローカルサービス、または API キーをお持ちのプロバイダーを選んでください。",
    "请选择本地服务，或选择你已拥有 API 密钥的服务提供商。",
    "Elige un servicio local o un proveedor para el que tengas una clave de API."
  ],
  "The provider uses your API account and may charge for requests.": [
    "제공업체의 API 계정을 사용하므로 요청에 요금이 부과될 수 있습니다.",
    "プロバイダーの API アカウントを使用するため、リクエストに料金がかかる場合があります。",
    "请求会使用你的 API 账户，服务提供商可能会收费。",
    "El proveedor utiliza tu cuenta de API y puede cobrar por las solicitudes."
  ],
  "Start an OpenAI-compatible service with the selected model installed before sending.": [
    "선택한 모델을 설치한 뒤 OpenAI 호환 서비스를 실행하세요.",
    "送信する前に、選択したモデルをインストールした OpenAI 互換サービスを起動してください。",
    "发送前，请启动已安装所选模型的 OpenAI 兼容服务。",
    "Antes de enviar, inicia un servicio compatible con OpenAI que tenga instalado el modelo seleccionado."
  ],
  "Where to run the assistant": [
    "AI 실행 위치",
    "アシスタントの実行先",
    "选择助手运行位置",
    "Dónde ejecutar el asistente"
  ],
  "Assistant model (optional)": [
    "AI 모델 (선택)",
    "アシスタントのモデル（任意）",
    "助手模型（可选）",
    "Modelo del asistente (opcional)"
  ],
  "Enter a key to send. You can preview without one.": [
    "요청을 보낼 때만 API 키가 필요합니다. 미리보기에는 필요하지 않습니다.",
    "API キーが必要なのは送信時です。プレビューはキーなしで確認できます。",
    "发送时需要 API 密钥，预览时无需填写。",
    "La clave de API solo es necesaria para enviar la solicitud. Puedes previsualizarla sin clave."
  ],
  "Local connection details": [
    "로컬 연결 정보",
    "ローカル接続の詳細",
    "本地连接详情",
    "Detalles de la conexión local"
  ],
  "For a different loopback port, set NWL_ASSISTANT_LOCAL_ORIGIN before starting the workbench.": [
    "다른 로컬 포트를 사용하려면 작업 공간을 시작하기 전에 NWL_ASSISTANT_LOCAL_ORIGIN을 설정하세요.",
    "別のループバックポートを使う場合は、ワークベンチを起動する前に NWL_ASSISTANT_LOCAL_ORIGIN を設定してください。",
    "若要改用其他本地环回端口，请在启动工作台前设置 NWL_ASSISTANT_LOCAL_ORIGIN。",
    "Para usar otro puerto local, configura NWL_ASSISTANT_LOCAL_ORIGIN antes de iniciar el entorno de trabajo."
  ],
  "Prompts measured: {count}": [
    "실측한 문장 {count}개",
    "測定したプロンプト：{count} 件",
    "已实测提示词：{count} 条",
    "Entradas medidas: {count}"
  ],
  "Leave this off to share only the weight coordinate and measured values.": [
    "선택하지 않으면 가중치 좌표와 실측 수치만 공유합니다.",
    "選択しない場合は、重みの座標と測定値だけを共有します。",
    "不勾选此项时，仅共享权重坐标和实测数值。",
    "Deja esta opción desactivada para compartir solo la coordenada del peso y los valores medidos."
  ],
  "Example: Change the predicted capital without changing an arithmetic answer.": [
    "예: 산술 문제의 답을 유지하면서 수도 질문의 예측을 바꿔 보세요.",
    "例：計算問題の答えはそのままで、首都を尋ねたときの予測を変える。",
    "例如：改变模型对首都的预测，同时保持算术题的答案不变。",
    "Ejemplo: cambiar la capital que predice el modelo y mantener su respuesta a una operación aritmética."
  ],
  "Destination": [
    "전송 주소",
    "送信先",
    "发送地址",
    "Destino"
  ],
  "Goal being shared": [
    "전송할 실험 목표",
    "共有する実験の目的",
    "将共享的实验目标",
    "Objetivo que se compartirá"
  ],
  "Measurements being shared: {count} prompts": [
    "전송할 실측 결과 · 문장 {count}개",
    "共有する測定結果：プロンプト {count} 件",
    "将共享的实测结果：{count} 条提示词",
    "Mediciones que se compartirán: {count} entradas"
  ],
  "Includes input, token and continuation text when available.": [
    "수집된 입력 문장, 토큰, 이어쓰기 텍스트도 포함합니다.",
    "記録されている場合は、入力、トークン、続きを示すテキストも含みます。",
    "如有记录，也会包含输入、词元和续写文本。",
    "Incluye los textos de entrada, los tokens y las continuaciones que estén disponibles."
  ],
  "Includes the weight coordinate and numeric results.": [
    "가중치 좌표와 수치 결과를 포함합니다.",
    "重みの座標と数値結果を含みます。",
    "包含权重坐标和数值结果。",
    "Incluye la coordenada del peso y los resultados numéricos."
  ],
  "Open the draft in Weight Studio to review and edit it before running the experiment.": [
    "가중치 스튜디오에서 초안을 열어 검토하고 수정한 뒤 실험을 실행하세요.",
    "重みスタジオで下書きを開き、内容を確認して必要な箇所を編集してから実験を実行してください。",
    "请先在权重工作台中打开并检查、编辑草案，然后再运行实验。",
    "Abre el borrador en el Estudio de pesos para revisarlo y editarlo antes de ejecutar el experimento."
  ],
  "Use the measured result in Weight Studio to verify this interpretation.": [
    "가중치 스튜디오의 실측 결과와 대조해 이 설명을 확인하세요.",
    "重みスタジオの測定結果と照らし合わせて、この説明を確認してください。",
    "请对照权重工作台中的实测结果验证此解读。",
    "Contrasta esta interpretación con el resultado medido en el Estudio de pesos."
  ],
  "Enter API key": [
    "API 키 입력",
    "API キーを入力",
    "输入 API 密钥",
    "Introducir clave de API"
  ],
  "Back to inputs": [
    "입력으로 돌아가기",
    "入力に戻る",
    "返回输入",
    "Volver a los datos"
  ],
  "Back to the measured result": [
    "실측 결과로 돌아가기",
    "測定結果に戻る",
    "返回实测结果",
    "Volver al resultado medido"
  ],
  "The preview stays on this workbench until you send the request.": [
    "요청을 보내기 전에는 이 작업 공간에서만 미리보기를 볼 수 있습니다.",
    "リクエストを送信するまでは、プレビューはこのワークベンチ内に留まります。",
    "发送请求前，预览只保留在此工作台中。",
    "La vista previa se queda en este entorno de trabajo hasta que envíes la solicitud."
  ]
});
