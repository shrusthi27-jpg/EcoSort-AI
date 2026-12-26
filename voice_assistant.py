
from gtts import gTTS
from io import BytesIO

WASTE_GUIDANCE = {
    "cardboard": {
        "en": "This is cardboard. Put it in the dry waste or paper recycling bin. Keep it clean and dry. Flatten the cardboard before disposal.",
        "hi": "यह गत्ता है। इसे सूखे कचरे या कागज के रीसाइक्लिंग डिब्बे में डालें। इसे साफ और सूखा रखें।",
        "mr": "हा पुठ्ठा आहे. तो सुका कचरा किंवा कागद पुनर्वापराच्या डब्यात टाका. तो स्वच्छ आणि कोरडा ठेवा."
    },
    "glass": {
        "en": "This is glass. Put it in the glass recycling bin where available. Empty and rinse it first. Handle broken glass carefully.",
        "hi": "यह कांच है। उपलब्ध होने पर इसे कांच के रीसाइक्लिंग डिब्बे में डालें। पहले इसे खाली करके साफ करें। टूटे हुए कांच को सावधानी से संभालें।",
        "mr": "ही काच आहे. सुविधा उपलब्ध असल्यास ती काच पुनर्वापराच्या डब्यात टाका. आधी ती रिकामी करून स्वच्छ करा. फुटलेल्या काचेची काळजीपूर्वक हाताळणी करा."
    },
    "metal": {
        "en": "This is metal. Put it in the metal recycling or dry waste bin. Empty and rinse metal containers before disposal.",
        "hi": "यह धातु है। इसे धातु रीसाइक्लिंग या सूखे कचरे के डिब्बे में डालें। पहले धातु के डिब्बों को खाली करके साफ करें।",
        "mr": "हे धातू आहे. ते धातू पुनर्वापर किंवा सुका कचरा डब्यात टाका. धातूचे डबे आधी रिकामे करून स्वच्छ करा."
    },
    "paper": {
        "en": "This is paper. Put it in the paper recycling or dry waste bin. Keep it clean and dry. Avoid recycling oily or food contaminated paper.",
        "hi": "यह कागज है। इसे कागज रीसाइक्लिंग या सूखे कचरे के डिब्बे में डालें। इसे साफ और सूखा रखें। तेल या भोजन से गंदे कागज को रीसाइक्लिंग में न डालें।",
        "mr": "हा कागद आहे. तो कागद पुनर्वापर किंवा सुका कचरा डब्यात टाका. तो स्वच्छ आणि कोरडा ठेवा. तेलकट किंवा अन्नामुळे खराब झालेला कागद पुनर्वापरात टाकू नका."
    },
    "plastic": {
        "en": "This is plastic. Empty and rinse it. Put it in the plastic recycling or dry waste bin if accepted by your local collection service.",
        "hi": "यह प्लास्टिक है। इसे खाली करके साफ करें। स्थानीय नियमों के अनुसार इसे प्लास्टिक रीसाइक्लिंग या सूखे कचरे के डिब्बे में डालें।",
        "mr": "हे प्लास्टिक आहे. ते रिकामे करून स्वच्छ करा. स्थानिक नियमांनुसार ते प्लास्टिक पुनर्वापर किंवा सुका कचरा डब्यात टाका."
    },
    "trash": {
        "en": "This is general waste. Put it in the residual or general waste bin. Follow your local waste disposal rules.",
        "hi": "यह सामान्य कचरा है। इसे सामान्य कचरे के डिब्बे में डालें। स्थानीय कचरा व्यवस्थापन नियमों का पालन करें।",
        "mr": "हा सामान्य कचरा आहे. तो सामान्य कचऱ्याच्या डब्यात टाका. स्थानिक कचरा व्यवस्थापन नियमांचे पालन करा."
    }
}

LANGUAGES = {
    "English": "en",
    "Hindi": "hi",
    "Marathi": "mr"
}


def get_voice_text(category, language):
    category = category.lower().strip()
    language_code = LANGUAGES.get(language, "en")

    if category not in WASTE_GUIDANCE:
        return "Sorry, waste category not recognized."

    return WASTE_GUIDANCE[category][language_code]


def generate_voice_audio(category, language):
    text = get_voice_text(category, language)

    language_code = LANGUAGES.get(language, "en")

    audio_buffer = BytesIO()

    speech = gTTS(
        text=text,
        lang=language_code,
        slow=False
    )

    speech.write_to_fp(audio_buffer)
    audio_buffer.seek(0)

    return audio_buffer.getvalue()
