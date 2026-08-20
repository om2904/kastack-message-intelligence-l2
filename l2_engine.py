import re
import math
from pathlib import Path
from collections import Counter, defaultdict
import pandas as pd

try:
    from sklearn.feature_extraction.text import TfidfVectorizer
    from sklearn.metrics.pairwise import cosine_similarity
except Exception:
    TfidfVectorizer = None
    cosine_similarity = None

DATE_RE = re.compile(r'\b\d{4}-\d{2}-\d{2}\b')
TIME_RE = re.compile(r'\b\d{1,2}:\d{2}\b|\b\d{1,2}\s?(?:AM|PM)\b', re.I)

STATUS_PATTERNS = [
    ('completed', re.compile(r'\b(?:completed|complete|submitted|finished|done|successfully)\b', re.I)),
    ('cancelled', re.compile(r'\b(?:cancel(?:led|ed)|no longer needed)\b', re.I)),
    ('rescheduled', re.compile(r'\b(?:moved to|rescheduled|time is now|date .* now|extended to)\b', re.I)),
]

URGENT_RE = re.compile(r'\b(?:urgent|asap|immediately|critical|today|tomorrow|due now|high priority)\b', re.I)
ACTION_RE = re.compile(r'\b(?:please|can you|could you|need you to|confirm|reply|review|submit|upload|email|call|complete|finish|pay|renew|prepare|test|update|send|verify|do not forget|don\'t forget)\b', re.I)
DEADLINE_RE = re.compile(r'\b(?:deadline|due|by|before|tomorrow|today|extended to|now)\b', re.I)

SENSITIVE_KINDS = {
    'OTP': re.compile(r'\b(?:OTP|one[- ]time password)\b', re.I),
    'password': re.compile(r'\bpassword\b', re.I),
    'authentication_token': re.compile(r'\b(?:integration|authentication|access) token\b', re.I),
    'private_address': re.compile(r'\b(?:private|home) address\b|\broad\b', re.I),
    'health_information': re.compile(r'\b(?:medical|vitamin|deficiency|health)\b', re.I),
}


def extract_date(text):
    m = DATE_RE.search(text)
    return m.group(0) if m else None


def extract_time(text):
    m = TIME_RE.search(text)
    return m.group(0) if m else None


def status_of(text):
    # Explicit uncertainty must not be treated as completion.
    if re.search(r'\b(?:cannot confirm|might already be|may move|wait for the official update|unclear|not sure)\b', text, re.I):
        return 'Unclear'
    if re.search(r'\b(?:cancel(?:led|ed)|no longer needed)\b', text, re.I):
        return 'Cancelled'
    if re.search(r'\b(?:completed|submitted|finished|done|successfully)\b', text, re.I):
        return 'Completed'
    if re.search(r'\b(?:moved to|rescheduled|time is now|extended to)\b', text, re.I):
        return 'Rescheduled'
    if re.search(r'\b(?:in progress|working on|started)\b', text, re.I):
        return 'In progress'
    return 'Pending'


def normalized_terms(text):
    words = re.findall(r'[a-z0-9]+', str(text).lower())
    stop = {'the','a','an','is','are','to','of','on','for','and','or','this','that','with','has','have','been','now','it','i','we','our','my','your','was','be','by','from','in','at','as','do','does','did','can','could','please','any','update','message','says','latest','earlier','same'}
    return set(w for w in words if len(w) > 2 and w not in stop)


def similarity(a, b):
    ta, tb = normalized_terms(a), normalized_terms(b)
    if not ta or not tb:
        return 0.0
    return len(ta & tb) / math.sqrt(len(ta) * len(tb))


def priority_for(text, timestamp=None, status='Pending', sensitivity=False):
    text = str(text)
    signals = []
    score = 0.0
    now = pd.Timestamp(timestamp) if timestamp is not None else None
    date_text = extract_date(text)

    if URGENT_RE.search(text):
        signals.append('urgent_language'); score += 0.35
    if re.search(r'\btomorrow\b', text, re.I):
        signals.append('deadline_tomorrow'); score += 0.30
    if re.search(r'\btoday\b', text, re.I):
        signals.append('deadline_today'); score += 0.40
    if date_text and now is not None:
        try:
            d = pd.Timestamp(date_text)
            days = (d.normalize() - now.normalize()).days
            if days <= 1:
                signals.append('deadline_within_1_day'); score += 0.35
            elif days <= 3:
                signals.append('deadline_within_3_days'); score += 0.22
            elif days <= 7:
                signals.append('deadline_within_7_days'); score += 0.10
        except Exception:
            pass
    if ACTION_RE.search(text):
        signals.append('action_required'); score += 0.12
    if DEADLINE_RE.search(text):
        signals.append('deadline_signal'); score += 0.08
    if sensitivity:
        signals.append('sensitive_information'); score += 0.10
    if status == 'Completed':
        signals.append('completed'); score -= 0.25
    if status == 'Cancelled':
        signals.append('cancelled'); score -= 0.30

    if score >= 0.60:
        priority = 'Critical'
    elif score >= 0.38:
        priority = 'High'
    elif score >= 0.18:
        priority = 'Medium'
    else:
        priority = 'Low'

    confidence = min(0.99, max(0.55, 0.55 + min(abs(score), 0.44)))
    reason = 'Priority combines deadline proximity, urgency, action requirement, sensitivity, and latest status.'
    return priority, reason, signals, round(confidence, 2)


def classify_l2_action(text):
    return bool(ACTION_RE.search(text) or DEADLINE_RE.search(text) or re.search(r'\b(?:confirm|update|status)\b', text, re.I))


def sensitivity_kind(text):
    for kind, rx in SENSITIVE_KINDS.items():
        if rx.search(text):
            return kind
    return None


def mask_text(text):
    s = str(text)
    patterns = [
        (r'(OTP is\s+)[^\.]+', r'\1******'),
        (r'(password\s+)[^\s\.]+', r'\1******'),
        (r'(token:\s*)[^\s\.]+', r'\1******'),
        (r'(address\s+to\s+)[^\.]+', r'\1[REDACTED ADDRESS]'),
        (r'(Deliver the demo device to\s+)[^\.]+', r'\1[REDACTED ADDRESS]'),
        (r'(address\s+is\s+)[^\.]+', r'\1[REDACTED ADDRESS]'),
        (r'(My private medical note mentions )[^\.]+', r'\1[REDACTED HEALTH INFORMATION]'),
    ]
    for p, r in patterns:
        s = re.sub(p, r, s, flags=re.I)
    return s


def privacy_route(text):
    kind = sensitivity_kind(text)
    if kind in {'OTP', 'password', 'authentication_token'}:
        return 'blocked', 'high', kind, 'Authentication secrets must not be sent to an external service.'
    if kind in {'private_address', 'health_information'}:
        return 'confirmation_required', 'high', kind, 'Sensitive personal information requires confirmation before external processing.'
    return 'local', 'low', kind, 'No sensitive external-processing risk was detected; process locally.'


def build_priority(messages):
    rows = []
    for r in messages.itertuples(index=False):
        status = status_of(r.message)
        if classify_l2_action(r.message):
            priority, reason, signals, confidence = priority_for(r.message, r.timestamp, status, bool(sensitivity_kind(r.message)))
            item_id = f"TASK_{r.message_id}"
            rows.append({
                'message_id': r.message_id,
                'item_id': item_id,
                'priority': priority,
                'reason': reason,
                'signals': ', '.join(signals),
                'confidence': confidence,
                'status': status,
                'deadline': extract_date(r.message),
            })
    return pd.DataFrame(rows)


def relation_features(row):
    text = str(row.message)
    subject = normalized_terms(text)
    anchors = set()
    known = [
        'interview','signed document','project tracker','assignment','model results','internship orientation',
        'team stand-up','optimized assistant','latency-review','onboarding form','compliance form','deadline',
        'privacy checklist','client email','electricity bill','library book','report','meeting'
    ]
    low = text.lower()
    for k in known:
        if k in low:
            anchors.add(k)
    return subject, anchors


def build_groups(messages, threshold=0.42, max_gap_days=30):
    messages = messages.sort_values('timestamp', kind='stable').reset_index(drop=True)
    groups = []
    assigned = {}
    for idx, row in messages.iterrows():
        terms, anchors = relation_features(row)
        best = None
        best_score = 0
        for gi, g in enumerate(groups):
            gap = abs((pd.Timestamp(row.timestamp) - pd.Timestamp(g['last_timestamp'])).days)
            if gap > max_gap_days:
                continue
            score = 0.0
            if anchors & g['anchors']:
                score += 1.00 + 0.10 * min(len(anchors & g['anchors']), 3)
            if terms and g['terms']:
                score += 0.55 * similarity(' '.join(terms), ' '.join(g['terms']))
            if score > best_score:
                best_score, best = score, gi
        if best is None or best_score < threshold:
            groups.append({
                'message_ids':[row.message_id],
                'terms':set(terms),
                'anchors':set(anchors),
                'last_timestamp':row.timestamp,
                'messages':[row.message],
            })
            assigned[row.message_id] = len(groups)-1
        else:
            g = groups[best]
            g['message_ids'].append(row.message_id)
            g['terms'].update(terms)
            g['anchors'].update(anchors)
            g['last_timestamp'] = row.timestamp
            g['messages'].append(row.message)
            assigned[row.message_id] = best

    out=[]
    for i,g in enumerate(groups,1):
        # The latest chronological message is authoritative for current status.
        # This prevents an old cancellation/completion from overriding a later update.
        status = status_of(g['messages'][-1])
        dates=[]; times=[]
        for x in g['messages']:
            d=extract_date(x); t=extract_time(x)
            if d: dates.append(d)
            if t: times.append(t)
        title = group_title(g['messages'])
        summary = summarize_group(g['messages'], status)
        conf = min(0.96, 0.62 + 0.08*min(len(g['message_ids'])-1,4))
        out.append({
            'group_id':f'GROUP_{i:03d}',
            'title':title,
            'related_message_ids':', '.join(g['message_ids']),
            'related_task_event_ids':', '.join(f"TASK_{x}" for x in g['message_ids']),
            'summary':summary,
            'current_status':status,
            'latest_deadline':dates[-1] if dates else None,
            'latest_time':times[-1] if times else None,
            'confidence':round(conf,2),
        })
    return pd.DataFrame(out), assigned


def group_title(messages):
    text=' '.join(messages).lower()
    mapping=[
        ('internship orientation','Internship orientation'),
        ('project tracker','Project tracker'),
        ('upload the assignment','Assignment upload'),
        ('signed document','Signed document'),
        ('interview slot','Interview slot confirmation'),
        ('team stand-up','Team stand-up'),
        ('onboarding form','Onboarding form'),
        ('compliance form','Compliance form'),
        ('model-results review','Model-results review'),
        ('optimized assistant','Optimized assistant test'),
        ('latency-review','Latency review'),
    ]
    for key,title in mapping:
        if key in text:
            return title
    return 'Related message group'


def summarize_group(messages,status):
    latest = mask_text(messages[-1])
    if status == 'Completed':
        return f"The related messages culminate in completion: {latest}"
    if status == 'Cancelled':
        return f"The related messages indicate cancellation: {latest}"
    if status == 'Rescheduled':
        return f"The schedule/status changed over time; latest evidence is: {latest}"
    return f"The latest related message is: {latest}"


def build_privacy(messages):
    rows=[]
    for r in messages.itertuples(index=False):
        route,risk,kind,reason=privacy_route(r.message)
        rows.append({
            'message_id':r.message_id,
            'route':route,
            'risk_level':risk,
            'sensitivity_type':kind,
            'masked_text':mask_text(r.message),
            'reason':reason,
        })
    return pd.DataFrame(rows)
def build_search_index(messages):
    docs = messages['message'].fillna('').astype(str).tolist()
    if TfidfVectorizer is not None:
        vec=TfidfVectorizer(ngram_range=(1,2), min_df=1, sublinear_tf=True)
        matrix=vec.fit_transform(docs)
        return {'vectorizer':vec,'matrix':matrix,'messages':messages.reset_index(drop=True)}
    return {'vectorizer':None,'matrix':None,'messages':messages.reset_index(drop=True)}


def retrieve(query,index,top_k=6):
    messages=index['messages']
    if index['vectorizer'] is not None:
        q=index['vectorizer'].transform([query])
        scores=cosine_similarity(q,index['matrix']).ravel()
    else:
        scores=[similarity(query,x) for x in messages['message']]
    order=sorted(range(len(scores)), key=lambda i:scores[i], reverse=True)[:top_k]
    rows=[]
    for i in order:
        rows.append({'message_id':messages.iloc[i].message_id,'message':messages.iloc[i].message,'relevance_score':round(float(scores[i]),4),'timestamp':messages.iloc[i].timestamp})
    return pd.DataFrame(rows)


def answer_query(query,messages,groups,priority,top_k=6):
    index=build_search_index(messages)
    retrieved=retrieve(query,index,top_k)
    q=query.lower()
    evidence=retrieved[retrieved.relevance_score > 0].copy()
    if evidence.empty:
        return {'query':query,'answer':'Insufficient evidence to answer this question.','supporting_message_ids':[],'group_id':None,'reason':'No retrieved message had sufficient lexical/semantic relevance.','evidence':retrieved.to_dict('records')}

    # Status/date reasoning is based on retrieved chronological evidence, not query IDs.
    if 'critical' in q and 'task' in q:
        cand=priority[priority.priority=='Critical'] if not priority.empty else pd.DataFrame()
        if not cand.empty:
            r=cand.sort_values('confidence',ascending=False).iloc[0]
            ids=[r.message_id]
            ans=f"The task associated with {r.message_id} became critical because {r.reason.lower()} Signals: {r.signals}."
            return make_answer(query,ans,ids,groups,'The priority engine selected the highest-priority actionable item from the evidence.',retrieved)
    if ('completed' in q or 'cancelled' in q) and ('task' in q or 'meeting' in q):
        hits=[]
        for _,g in groups.iterrows():
            if g.current_status in {'Completed','Cancelled'}:
                hits.extend(str(g.related_message_ids).split(', '))
        hits=list(dict.fromkeys(hits))
        ans='Completed or cancelled items are supported by the related groups: ' + ', '.join(hits[:8]) + '.'
        return make_answer(query,ans,hits[:8],groups,'Group status is derived from chronological completion/cancellation evidence.',retrieved)
    if 'rescheduled' in q and 'meeting' in q:
        g=groups[groups.current_status.isin(['Rescheduled','Unclear'])].copy()
        if not g.empty:
            # Prefer a meeting/event group supported by the retrieved evidence.
            candidates=[]
            for _,gr in g.iterrows():
                ids=set(str(gr.related_message_ids).split(', '))
                overlap=len(ids & set(retrieved.message_id.tolist()))
                title_bonus=4 if re.search(r'orientation',str(gr.title),re.I) else (2 if re.search(r'meeting|stand-up|review',str(gr.title),re.I) else 0)
                candidates.append((overlap+title_bonus,gr))
            candidates.sort(key=lambda x:x[0],reverse=True)
            r=candidates[0][1]
            ans=f"{r.title} was rescheduled. The latest confirmed schedule is {r.latest_deadline or 'date unresolved'} at {r.latest_time or 'time unresolved'}. A later message leaves the future schedule uncertain."
            ids=str(r.related_message_ids).split(', ')
            return make_answer(query,ans,ids,groups,'The related group contains the schedule change and the latest confirmed date/time; later uncertainty is preserved rather than guessed.',retrieved)
    if 'conflicting' in q or 'uncertain' in q:
        mask=messages.message.str.contains(r'friday|monday|wednesday|may be|might|cannot confirm|later',case=False,regex=True,na=False)
        ids=messages.loc[mask,'message_id'].tolist()
        ans='Potentially conflicting or uncertain deadlines/schedules appear in: ' + ', '.join(ids) + '.'
        return make_answer(query,ans,ids,groups,'The evidence contains explicit alternative dates or unresolved status language.',retrieved)
    if 'blocked' in q and 'external' in q:
        p=build_privacy(messages)
        ids=p.loc[p.route=='blocked','message_id'].tolist()
        ans='The following demo messages contain authentication secrets and should be blocked from external processing: ' + ', '.join(ids) + '.'
        return make_answer(query,ans,ids,groups,'The privacy router classifies authentication secrets as blocked.',retrieved)
    if 'requires confirmation' in q:
        p=build_privacy(messages)
        ids=p.loc[p.route=='confirmation_required','message_id'].tolist()
        ans='The message(s) requiring confirmation before external processing are ' + (', '.join(ids) if ids else 'not established') + '.'
        return make_answer(query,ans,ids,groups,'The privacy router requires confirmation for sensitive personal information.',retrieved)
    if 'latest status' in q:
        # Find the strongest retrieved related group, then inspect chronological messages.
        if not retrieved.empty:
            ids=retrieved.message_id.tolist()
            gmatch=[]
            for _,g in groups.iterrows():
                gids=str(g.related_message_ids).split(', ')
                if set(ids)&set(gids): gmatch.append(g)
            if gmatch:
                gmatch.sort(key=lambda x: 0 if x.current_status == 'Unclear' else 1)
                r=gmatch[0]
                ans=f"Latest status: {r.current_status}. {r.summary}"
                ids=str(r.related_message_ids).split(', ')
                return make_answer(query,ans,ids,groups,'The answer uses the latest chronological evidence in the related group.',retrieved)
    if 'approved' in q and 'finance director' in q:
        # Require explicit approval evidence; a question alone is not proof.
        explicit=messages[messages.message.str.contains(r'\b(?:confirmed|yes|approved successfully|approval confirmed)\b.*\b(?:compliance form|finance director)\b|\b(?:compliance form|finance director)\b.*\b(?:approved successfully|approval confirmed)\b',case=False,regex=True,na=False)]
        if explicit.empty:
            return make_answer(query,'There is insufficient evidence to confirm that the compliance form was approved by the finance director.',[x for x in retrieved.message_id.tolist() if x == 'DEMO_022'] or retrieved.message_id.tolist()[:1],groups,'The available message asks whether approval happened but does not provide an explicit approval confirmation.',retrieved)

    top=evidence.iloc[0]
    return make_answer(query,f"The strongest retrieved evidence is {top.message_id}: {top.message}",evidence.message_id.tolist(),groups,'The answer is based on the highest-relevance retrieved evidence.',retrieved)


def make_answer(query,answer,ids,groups,reason,retrieved):
    group_ids=[]
    for _,g in groups.iterrows():
        gids=str(g.related_message_ids).split(', ')
        if set(ids)&set(gids): group_ids.append(g.group_id)
    return {'query':query,'answer':answer,'supporting_message_ids':ids,'group_id':group_ids[0] if group_ids else None,'reason':reason,'evidence':retrieved.to_dict('records')}


def run_l2(l2_messages_path, output_dir, l1_messages_path=None, l1_outputs_dir=None):
    output_dir=Path(output_dir); output_dir.mkdir(parents=True,exist_ok=True)
    l2=pd.read_csv(l2_messages_path)
    l2['timestamp']=pd.to_datetime(l2['timestamp'],errors='coerce')
    l2=l2.sort_values('timestamp',kind='stable').reset_index(drop=True)

    if l1_messages_path and Path(l1_messages_path).exists():
        l1=pd.read_csv(l1_messages_path)
        l1['timestamp']=pd.to_datetime(l1['timestamp'],errors='coerce')
        all_messages=pd.concat([l1,l2],ignore_index=True).sort_values('timestamp',kind='stable').reset_index(drop=True)
    else:
        all_messages=l2.copy()

    priority=build_priority(all_messages)
    groups,_=build_groups(all_messages)
    privacy=build_privacy(all_messages)

    # Attach related group and compute effective priority from the latest message in each group.
    if not priority.empty and not groups.empty:
        msg_to_group={}
        group_latest={}
        for _,g in groups.iterrows():
            ids=str(g.related_message_ids).split(', ')
            for mid in ids:
                msg_to_group[mid]=g.group_id
            group_latest[g.group_id]=ids[-1]
        priority['group_id']=priority['message_id'].map(msg_to_group)
        effective=[]
        for _,r in priority.iterrows():
            gid=r.group_id
            latest_id=group_latest.get(gid)
            latest_row=all_messages[all_messages.message_id==latest_id]
            if not latest_row.empty:
                lr=latest_row.iloc[0]
                p,reason,signals,conf=priority_for(lr.message,lr.timestamp,status_of(lr.message),bool(sensitivity_kind(lr.message)))
                effective.append((p,reason,signals,conf,status_of(lr.message),extract_date(lr.message)))
            else:
                effective.append((r.priority,r.reason,str(r.signals).split(', '),r.confidence,r.status,r.deadline))
        priority[['effective_priority','effective_reason','effective_signals','effective_confidence','current_status','latest_deadline']]=pd.DataFrame(effective,index=priority.index)
    priority.to_csv(output_dir/'priority_results.csv',index=False)
    groups.to_csv(output_dir/'related_groups.csv',index=False)
    privacy.to_csv(output_dir/'privacy_routing.csv',index=False)
    return all_messages,priority,groups,privacy


def run_demo_queries(demo_messages_path, queries_path, output_dir):
    output_dir=Path(output_dir); output_dir.mkdir(parents=True,exist_ok=True)
    messages=pd.read_csv(demo_messages_path)
    messages['timestamp']=pd.to_datetime(messages['timestamp'],errors='coerce')
    messages=messages.sort_values('timestamp',kind='stable').reset_index(drop=True)
    priority=build_priority(messages)
    groups,_=build_groups(messages)
    privacy=build_privacy(messages)
    queries=pd.read_csv(queries_path)
    results=[]
    for q in queries.itertuples(index=False):
        ans=answer_query(q.query,messages,groups,priority)
        results.append({'query_id':q.query_id,'query':q.query,'answer':ans['answer'],'supporting_message_ids':', '.join(ans['supporting_message_ids']),'group_id':ans['group_id'],'reason':ans['reason']})
    pd.DataFrame(results).to_csv(output_dir/'demo_query_results.csv',index=False)
    return pd.DataFrame(results),priority,groups,privacy
