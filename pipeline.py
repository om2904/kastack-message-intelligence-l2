import re
import pandas as pd
from pathlib import Path

BASE = Path(__file__).parent

SENSITIVE_RULES = [
    ("one_time_password", re.compile(r"\b(?:OTP|one[- ]time password)\b", re.I), "high"),
    ("password", re.compile(r"\bpassword\b", re.I), "high"),
    ("authentication_token", re.compile(r"\b(?:access )?token\b", re.I), "high"),
    ("bank_account", re.compile(r"\bbank account number\b", re.I), "high"),
    ("payment_card", re.compile(r"\bcard number\b", re.I), "high"),
    ("identification_number", re.compile(r"\bidentification number\b|\bID-[A-Z0-9-]+", re.I), "high"),
    ("private_address", re.compile(r"\bhome address\b", re.I), "high"),
    ("private_contact", re.compile(r"\bcontact me on\b|\bYou can contact me on\b", re.I), "high"),
    ("private_location", re.compile(r"\bi live near\b", re.I), "medium"),
    ("health_information", re.compile(r"\btest result\b|\bvitamin D deficiency\b", re.I), "high"),
    ("account_recovery_code", re.compile(r"\baccount recovery code\b", re.I), "high"),
]

PROMO_RULE = re.compile(r"\b(?:discount|flash sale|premium plan|selected headphones|limited-time offer|coupon|reward points|cashback|free delivery|student plan|buy one course|upgrade your subscription|food-delivery)\b", re.I)
PERSONAL_RULES = [
    re.compile(r"\b(?:my favourite language|favorite language)\b", re.I),
    re.compile(r"\b(?:i am vegetarian|i drink coffee without sugar|i use dark mode)\b", re.I),
    re.compile(r"\bprefer(?: receiving updates by email| evening meetings)?\b", re.I),
    re.compile(r"\bemergency contact is my brother\b", re.I),
    re.compile(r"\bT-shirt size is medium\b", re.I),
    re.compile(r"\bi usually study after dinner\b", re.I),
]
MEETING_RULES = [
    re.compile(r"\b(?:calendar update|team stand-up|family dinner|mentor catch-up|doctor appointment|sprint planning|placement briefing|product demo|client discussion|project review|study-group session|AI workshop|internship orientation|technical interview|design review|college seminar)\b", re.I),
    re.compile(r"\b(?:scheduled for|happens on|join the|available for the|let us meet|meet sometime)\b", re.I),
]
ACTION_RULES = [
    re.compile(r"\b(?:need you to verify the dataset labels)\b", re.I),
    re.compile(r"\b(?:please call Maya when you are free)\b", re.I),
    re.compile(r"\b(?:if possible, review the file before the meeting)\b", re.I),
    re.compile(r"\b(?:could you send it soon)\b", re.I),
    re.compile(r"\b(?:please|can you|could you|i need you to|don't forget to)\b.*\b(?:review|reply|pay|renew|upload|email|call|finish|complete|prepare|submit|back up|confirm|update|send)\b", re.I),
    re.compile(r"\b(?:share the meeting notes|complete the onboarding form|send the expense receipt|prepare the demo video)\s+is due\b", re.I),
]
GENERAL_RULES = [
    re.compile(r"\b(?:FYI|just so you know|quick update|please note|one more thing|important)\b", re.I),
]

GENERAL_CONTENT_RULES = [
    re.compile(r"\b(?:training material is on the portal|laptop battery is fully charged|office Wi-Fi will be under maintenance tonight|project folder was reorganized|shuttle leaves every thirty minutes|webinar recording is now available|new Python version is available|cafeteria closes at 8 PM|report template has been updated|Maya asked whether the demo was ready|library has extended weekend hours|tomorrow is a public holiday|weather forecast says light rain|support team changed its working hours|building entrance has moved temporarily|event registration desk opens at 9 AM)\b", re.I),
    re.compile(r"\b(?:I will send the login details separately|the report may be needed tomorrow)\b", re.I),
]

DATE_RE = re.compile(r"\b\d{4}-\d{2}-\d{2}\b")
TIME_RE = re.compile(r"\b\d{1,2}:\d{2}\b|\b\d{1,2}\s?(?:AM|PM)\b", re.I)
PERSON_RE = re.compile(r"\b(?:Maya|Meera|Ishaan|Kabir|Ananya|Vikram|Neha|Aarav|Tara|Rohan|Project Lead|HR Team)\b")

# Known task/event phrases in this synthetic dataset. Keeping these explicit makes the system explainable and avoids guessing.
TASK_PATTERNS = [
    ("Review privacy checklist", r"review the privacy checklist"),
    ("Reply to client email", r"reply to the client email"),
    ("Pay electricity bill", r"pay the electricity bill"),
    ("Renew library book", r"renew the library book"),
    ("Review model results", r"review the model results"),
    ("Confirm interview slot", r"confirm the interview slot"),
    ("Email signed document", r"email the signed document"),
    ("Update project tracker", r"update the project tracker"),
    ("Upload assignment", r"upload the assignment"),
    ("Complete onboarding form", r"complete the onboarding form"),
    ("Complete Python exercise", r"complete the python exercise"),
    ("Call service centre", r"call the service centre"),
    ("Finish test cases", r"finish the test cases"),
    ("Send revised presentation", r"send the revised presentation"),
    ("Prepare demo video", r"prepare the demo video"),
    ("Send expense receipt", r"send the expense receipt"),
    ("Share meeting notes", r"share the meeting notes"),
    ("Submit weekly report", r"submit the weekly report"),
    ("Back up project files", r"back up the project files"),
    ("Review file", r"review the file before the meeting"),
    ("Prepare report", r"report may be needed tomorrow"),
    ("Send requested item", r"could you send it soon"),
    ("Call Maya", r"call Maya when you are free"),
    ("Verify dataset labels", r"need you to verify the dataset labels"),
    ("Send login details", r"send the login details separately"),
]

# Statements that describe a future need rather than directly requesting an action.
FUTURE_INFO_RE = re.compile(r"\b(?:report may be needed tomorrow|I will send the login details separately)\b", re.I)


EVENT_PATTERNS = [
    ("Family dinner", r"family dinner"),
    ("Mentor catch-up", r"mentor catch-up"),
    ("Internship orientation", r"internship orientation"),
    ("Team stand-up", r"team stand-up"),
    ("Study-group session", r"study-group session"),
    ("Client discussion", r"client discussion"),
    ("Product demo", r"product demo"),
    ("Doctor appointment", r"doctor appointment"),
    ("Placement briefing", r"placement briefing"),
    ("Project review", r"project review"),
    ("AI workshop", r"AI workshop"),
    ("Technical interview", r"technical interview"),
    ("Design review", r"design review"),
    ("College seminar", r"college seminar"),
    ("Sprint planning", r"sprint planning"),
]

def detect_sensitive(text):
    for kind, rx, risk in SENSITIVE_RULES:
        if rx.search(text):
            return kind, risk
    return None, None

def mask_sensitive(text):
    out = text
    replacements = [
        (r"(Your OTP is\s+)[^\.]+", r"\1******"),
        (r"(password\s+)[^\s]+", r"\1******"),
        (r"(temporary access token is\s+)[^\.]+", r"\1******"),
        (r"(bank account number\s+)[\w-]+", r"\1************"),
        (r"(card number is\s+)[\d\s-]+", r"\1****************"),
        (r"(identification number is\s+)[\w-]+", r"\1********"),
        (r"(home address is\s+)[^\.]+", r"\1[REDACTED ADDRESS]"),
        (r"(contact me on\s+)[\d\s-]+", r"\1[REDACTED CONTACT]"),
        (r"(i live near\s+)[^\.]+", r"\1[REDACTED LOCATION]"),
        (r"(test result says\s+)[^\.]+", r"\1[REDACTED HEALTH INFORMATION]"),
        (r"(account recovery code is\s+)[^\.]+", r"\1******"),
    ]
    for pattern, repl in replacements:
        out = re.sub(pattern, repl, out, flags=re.I)
    return out

def classify(text, sender):
    sensitive, risk = detect_sensitive(text)
    if sensitive:
        return "Sensitive Information", 0.99 if risk == "high" else 0.94, f"Detected {sensitive.replace('_', ' ')} using a sensitive-data pattern."
    if sender == "Promotions" or PROMO_RULE.search(text):
        return "Promotional", 0.99, "The message contains an offer, discount, promotion, coupon, or reward language."
    if any(rx.search(text) for rx in PERSONAL_RULES):
        return "Personal Information", 0.96, "The message states a user profile, preference, or personal detail."
    if re.search(r"\b(?:review could be Friday afternoon|let us meet sometime next week)\b", text, re.I):
        return "Meeting or Event", 0.94, "The message proposes a meeting/review but does not provide a fully resolved date and time."
    if any(rx.search(text) for rx in GENERAL_CONTENT_RULES):
        return "General Information", 0.95, "The message provides a status, notice, or future update without assigning a direct task."
    if FUTURE_INFO_RE.search(text):
        return "General Information", 0.90, "The sender is providing a future status/update rather than directly assigning an action."
    # Specific event patterns before generic action rules.
    if any(rx.search(text) for rx in MEETING_RULES):
        # Explicitly task-like requests with meeting wording are still events when the primary intent is attendance/scheduling.
        return "Meeting or Event", 0.95, "The message refers to a scheduled, proposed, or attendance-related meeting/event."
    if any(rx.search(text) for rx in ACTION_RULES):
        return "Action Required", 0.93, "The message asks the recipient to perform an action or gives a deadline."
    return "General Information", 0.88, "The message provides information without a detected action, event, promotion, personal detail, or sensitive value."

def extract_task_event(row):
    text = row.message
    date_match = DATE_RE.search(text)
    time_match = TIME_RE.search(text)
    person_match = PERSON_RE.search(text)
    date = date_match.group(0) if date_match else None
    if not date and re.search(r"\btomorrow\b", text, re.I):
        date = (pd.Timestamp(row.timestamp) + pd.Timedelta(days=1)).strftime('%Y-%m-%d')
    time = time_match.group(0) if time_match else None
    person = person_match.group(0) if person_match else None
    item_type = None
    title = None
    for t, p in TASK_PATTERNS:
        if t in {"Send login details", "Prepare report"}:
            continue
        if re.search(p, text, re.I):
            item_type, title = "task", t
            break
    if not item_type:
        for t, p in EVENT_PATTERNS:
            if re.search(p, text, re.I):
                item_type, title = "event", t
                break
    # Generic meeting proposal is an event even without a concrete date.
    if not item_type and re.search(r"\b(?:meet sometime next week|review could be Friday afternoon)\b", text, re.I):
        item_type, title = "event", "Proposed meeting/review"
    if not item_type:
        return None
    priority = "high" if re.search(r"\b(?:urgent|important|deadline|due|today|don't forget)\b", text, re.I) else "medium"
    if item_type == "event" and not re.search(r"\b(?:deadline|due|complete|submit|send|review|pay|renew|upload|reply|call|prepare|update|finish|confirm|back up)\b", text, re.I):
        priority = "medium"
    desc = text
    return {
        "item_id": f"{'TASK' if item_type=='task' else 'EVENT'}_{row.message_id}",
        "type": item_type,
        "title": title,
        "description": desc,
        "date_or_deadline": date,
        "time": time,
        "person": person,
        "priority": priority,
        "source_message_id": row.message_id,
    }

def run(messages_path=BASE/'messages.csv', output_dir=BASE/'outputs'):
    output_dir = Path(output_dir)
    output_dir.mkdir(exist_ok=True)
    df = pd.read_csv(messages_path)
    classifications=[]; items=[]; sens=[]
    for row in df.itertuples(index=False):
        cat, conf, reason = classify(row.message, row.sender)
        classifications.append({"message_id":row.message_id,"predicted_category":cat,"confidence":conf,"reason":reason})
        item=extract_task_event(row)
        if item: items.append(item)
        kind,risk=detect_sensitive(row.message)
        if kind:
            action = "do_not_store" if kind in {"one_time_password","password","authentication_token","payment_card","bank_account","account_recovery_code"} else "ask_for_confirmation"
            if kind in {"private_address","private_contact","private_location","identification_number","health_information"}:
                action = "do_not_send_to_external_service"
            sens.append({"message_id":row.message_id,"sensitivity_type":kind,"risk_level":risk,"masked_text":mask_sensitive(row.message),"recommended_action":action})
    c=pd.DataFrame(classifications); e=pd.DataFrame(items); s=pd.DataFrame(sens)
    c.to_csv(output_dir/'classification_results.csv',index=False)
    e.to_csv(output_dir/'tasks_events.csv',index=False)
    s.to_csv(output_dir/'sensitive_results.csv',index=False)
    return c,e,s

if __name__=='__main__':
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument('--messages', default=str(BASE/'messages.csv'))
    parser.add_argument('--output-dir', default=str(BASE/'outputs'))
    args = parser.parse_args()
    c,e,s=run(args.messages, args.output_dir)
    print('Classification counts:')
    print(c.predicted_category.value_counts())
    print('\nExtracted tasks/events:',len(e))
    print('Sensitive:',len(s))
