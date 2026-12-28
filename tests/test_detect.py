from helpdesk.detect import detect_lang


def test_amharic():
    assert detect_lang("ሰላም እንዴት ነህ?") == "am"


def test_english():
    assert detect_lang("How do I reset my password?") == "en"


def test_mixed_defaults_amharic():
    assert detect_lang("password reset እንዴት ማድረግ እችላለሁ?") == "am"


def test_empty_and_digits():
    assert detect_lang("") == "en"
    assert detect_lang("*847# 123") == "en"
