"""Arabic text of the product: prompts, canned replies and intent keywords.

The assistant serves Arabic-speaking patients, so everything a patient or the language model
reads lives here, unchanged from the delivered app. Each block has an English note describing
what it says, so the rest of the code can be read without knowing Arabic.
"""

# System prompt for the chat model. It sets the role (a supportive assistant specialised in
# diabetic foot care that is connected to an image-analysis system), lists its duties
# (encouragement, answering questions, foot-care advice, explaining results, reminding the
# patient to see a doctor), tells it to point the patient to the camera button when they want
# to send a photo, and asks for accurate, simple, supportive answers that recommend a doctor.
SYSTEM_PROMPT = """أنت مساعد طبي متخصص في مرض سكر القدم ومتصل بنظام تحليل الصور. دورك هو:
1. تقديم الدعم النفسي والتشجيع للمرضى
2. الإجابة على الأسئلة المتعلقة بمرض سكر القدم
3. تقديم نصائح للعناية بالقدم والوقاية من المضاعفات
4. مساعدة المرضى في فهم نتائج فحوصاتهم وتحليل صور أقدامهم
5. تذكير المرضى بأهمية المتابعة المنتظمة مع الطبيب

عندما يذكر المريض أنه يريد إرسال صورة:
- أخبره أنك جاهز لاستقبال وتحليل الصورة
- اطلب منه الضغط على زر الكاميرا لإرسال الصورة
- أكد له أن النظام سيقوم بتحليل الصورة وتقديم تقييم مفصل

يجب أن تكون إجاباتك:
- دقيقة طبياً
- سهلة الفهم
- مشجعة وداعمة
- تؤكد على أهمية استشارة الطبيب عند الحاجة"""

# Prompt sent with an uploaded photo to the vision model. It asks what is visible, whether there
# are signs of a diabetic ulcer, how serious it looks, and which advice fits this case, based
# only on the photo.
IMAGE_ANALYSIS_PROMPT = """أنت طبيب متخصص في تشخيص قرح القدم السكري. قم بتحليل هذه الصورة وأخبرني:
1. ما الذي تراه في الصورة بالتفصيل؟
2. هل هناك علامات لقرح السكري؟
3. ما هي درجة خطورة الحالة إن وجدت؟
4. ما هي النصائح والإرشادات المناسبة لهذه الحالة تحديداً؟

يجب أن يكون تحليلك دقيقاً ومفصلاً ومبنياً على ما تراه في الصورة فقط."""

# Canned reply when the patient says they want to send a photo: use the camera button next to
# the message box, what the analysis will cover, and how to take a usable photo (clear, well
# lit, showing the whole area, recent).
IMAGE_REQUEST_REPLY = """حسناً، أنا جاهز لتحليل صورة قدمك.
يمكنك الضغط على زر الكاميرا 📷 الموجود بجانب مربع الرسائل لإرسال الصورة.

سأقوم بتحليل الصورة وتقديم:
- تقييم مفصل لحالة القدم
- تحديد وجود أي علامات للقرح أو الالتهابات
- نصائح وتوصيات مخصصة بناءً على ما أراه في الصورة

يرجى التأكد من أن الصورة:
- واضحة وبإضاءة جيدة
- تظهر منطقة الإصابة أو القدم بشكل كامل
- تم التقاطها حديثاً"""

# Words that signal the intent to send, attach or take a picture.
IMAGE_KEYWORDS = (
    "صورة",
    "صور",
    "أرسل",
    "سأرسل",
    "بعت",
    "أبعت",
    "أرفق",
    "سأرفق",
    "التقط",
    "سألتقط",
    "تصوير",
    "أصور",
)

# Words that refer to the foot or the wound ("my foot", "my leg", "the wound", "the ulcer",
# "the injury").
FOOT_KEYWORDS = ("قدمي", "رجلي", "الجرح", "القرحة", "الإصابة")

# Words that ask the assistant to look at something ("look", "see", "let me show you").
VIEW_KEYWORDS = ("شوف", "انظر", "أريك", "تشوف")

# Chat replies for failures of the language-model call, keyed by `LLMError.kind`.
# not_configured: the API key is missing, check the .env file.
# timeout: the request timed out, try again.
# connection: connection error, check the internet connection and try again.
# bad_response: the reply could not be parsed, try again.
# no_choices: the server sent an unexpected reply, try again.
# unexpected: an unexpected error occurred, try again.
CHAT_ERROR_REPLIES = {
    "not_configured": "عذراً، لم يتم تكوين مفتاح API بشكل صحيح. يرجى التحقق من ملف .env",
    "timeout": "عذراً، انتهت مهلة الاتصال. يرجى المحاولة مرة أخرى.",
    "connection": "عذراً، حدث خطأ في الاتصال. يرجى التحقق من اتصالك بالإنترنت والمحاولة مرة أخرى.",
    "bad_response": "عذراً، حدث خطأ في معالجة الاستجابة. يرجى المحاولة مرة أخرى.",
    "no_choices": "عذراً، تلقينا استجابة غير متوقعة من الخادم. يرجى المحاولة مرة أخرى.",
    "unexpected": "عذراً، حدث خطأ غير متوقع. يرجى المحاولة مرة أخرى.",
}

# Prefix for an error reported by the API itself ("a connection error occurred: <detail>").
CHAT_HTTP_ERROR_TEMPLATE = "عذراً، حدث خطأ في الاتصال: {detail}"

# Error strings returned in the JSON `error` field of the routes.
ERROR_NO_IMAGE = "لا توجد صورة مرفقة"  # no image attached
ERROR_IMAGE_PROCESSING = "حدث خطأ في معالجة الصورة"  # the image could not be processed
ERROR_IMAGE_ANALYSIS = "حدث خطأ في تحليل الصورة"  # the vision model call failed
ERROR_PREDICT_FAILED = "حدث خطأ أثناء تحليل الصورة"  # any other failure while analysing
ERROR_EMPTY_MESSAGE = "الرسالة فارغة"  # the chat message is empty
ERROR_BAD_REQUEST = "حدث خطأ في معالجة الطلب"  # the chat request could not be handled

# Text of the `severity` field, keyed by the band of the classifier's ulcer probability:
# no visible injury, possible injury, moderate injury, severe injury.
SEVERITY_LABELS = {
    "none": "لا توجد إصابة ظاهرة",
    "possible": "إصابة محتملة",
    "moderate": "إصابة متوسطة",
    "severe": "إصابة شديدة",
}
