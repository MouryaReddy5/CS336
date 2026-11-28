"""PII masking: the assignment's formats plus tricky positives and negatives."""
import pytest

from data_pipeline.pii import EMAIL_TOKEN, IP_TOKEN, PHONE_TOKEN, mask_emails, mask_ips, mask_phone_numbers, mask_pii


@pytest.mark.parametrize("email", [
    "test@gmail.com", "first.last@cs.stanford.edu", "a+tag@sub.example.co.uk", "x_y-z%1@my-host.io", "UPPER@EXAMPLE.ORG",
])
def test_email_positive(email):
    out, n = mask_emails(f"Contact me at {email} please.")
    assert n == 1 and out == f"Contact me at {EMAIL_TOKEN} please."


def test_email_sentence_punctuation_and_brackets():
    assert mask_emails("Mail a@b.com.") == (f"Mail {EMAIL_TOKEN}.", 1)
    assert mask_emails("(bob@site.org)") == (f"({EMAIL_TOKEN})", 1)
    assert mask_emails("<x@y.net>, z@w.edu;")[1] == 2


@pytest.mark.parametrize("text", ["user@localhost", "@handle on twitter", "a @ b.com", "price 5@3.50", "name@domain."])
def test_email_negative(text):
    assert mask_emails(text)[1] == 0


@pytest.mark.parametrize("phone", [
    "2831823829", "(283)-182-3829", "(283) 182 3829", "283-182-3829", "283.182.3829", "+1 283 182 3829", "1-283-182-3829",
])
def test_phone_positive(phone):
    out, n = mask_phone_numbers(f"Call {phone} now")
    assert n == 1 and out == f"Call {PHONE_TOKEN} now", out


@pytest.mark.parametrize("text", [
    "card 4111111111111111",      # 16 digits: the look-arounds keep it from matching
    "id 12345678901234",          # 14 digits
    "zip 94305-1234",             # 5+4, not 3+3+4
    "call 182-3829",              # 7 digits, no area code
    "year 2024 and 2025",
])
def test_phone_negative(text):
    assert mask_phone_numbers(text)[1] == 0


@pytest.mark.parametrize("ip", ["0.0.0.0", "192.168.1.1", "255.255.255.255", "10.0.0.254", "8.8.8.8"])
def test_ip_positive(ip):
    assert mask_ips(f"server {ip} is up") == (f"server {IP_TOKEN} is up", 1)
    assert mask_ips(f"at {ip}.") == (f"at {IP_TOKEN}.", 1)  # sentence-final period


@pytest.mark.parametrize("text", ["256.1.1.1", "1.2.3", "1.2.3.4.5", "01.2.3.4x", "192.168.1.300"])
def test_ip_negative(text):
    assert mask_ips(text)[1] == 0


def test_known_false_positive_version_string():
    # documented limitation: a four-part version number is indistinguishable from an IP
    assert mask_ips("upgrade to version 1.2.3.4")[1] == 1


def test_mask_pii_combined_and_order():
    text = "Email jo@x.com, phone (555) 123-4567, host 10.1.2.3."
    out, counts = mask_pii(text)
    assert counts == {"email": 1, "ip": 1, "phone": 1}
    assert out == f"Email {EMAIL_TOKEN}, phone {PHONE_TOKEN}, host {IP_TOKEN}."
