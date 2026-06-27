"""
generate_dataset.py
Generates a labelled dataset of Indian legal case descriptions for training
the LegalAI case-classification model.

Categories: civil, criminal, consumer, family, labour, cyber

This dataset is built from realistic Indian legal case scenarios using
templated sentence generation with variation in names, amounts, locations,
and circumstances -- producing a genuinely usable labelled text dataset
for TF-IDF + Naive Bayes training (no public dataset matches this exact
6-category taxonomy, so this is the standard approach for domain-specific
mini-projects).
"""
import csv
import random

random.seed(42)

names = ["Ramesh","Suresh","Priya","Anita","Vikram","Kavita","Arjun","Meera",
         "Rahul","Sneha","Manoj","Divya","Sanjay","Pooja","Ajay","Neha",
         "Rajesh","Lakshmi","Vijay","Sunita","Karthik","Swathi","Naveen","Asha"]

places = ["Hyderabad","Secunderabad","Warangal","Vijayawada","Guntur","Nellore",
          "Karimnagar","Khammam","Nizamabad","Tirupati"]

amounts = ["Rs. 50,000","Rs. 1,20,000","Rs. 75,000","Rs. 2,00,000","Rs. 35,000",
           "Rs. 5,00,000","Rs. 90,000","Rs. 15,000","Rs. 3,00,000","Rs. 60,000"]

companies = ["Flipkart","Amazon","a local electronics showroom","an online furniture store",
             "a mobile phone dealer","a travel agency","an insurance company","a courier company"]

# ── TEMPLATES PER CATEGORY ──────────────────────────────────
templates = {

"civil": [
 "{n1} occupied my ancestral land in {place} and refuses to vacate despite repeated requests.",
 "I purchased a plot in {place} from {n1} but he is not transferring the registration documents.",
 "My landlord {n1} is refusing to return my security deposit of {amt} after I vacated the rented house.",
 "There is a boundary dispute between my property and my neighbour {n1}'s property in {place}.",
 "{n1} took a loan of {amt} from me and is not repaying despite a written agreement.",
 "I signed a sale agreement with {n1} for a house in {place} but he backed out after taking advance payment.",
 "My brother {n1} is claiming a share in our ancestral property without any legal right.",
 "The builder {n1} delayed possession of my flat in {place} by two years beyond the agreed date.",
 "{n1} is trespassing on my farmland in {place} and damaging the crops every season.",
 "I want to file a partition suit against my cousin {n1} for our joint family property.",
 "{n1} violated the terms of our rental agreement by subletting the property without my permission.",
 "My tenant {n1} has not paid rent for six months and refuses to vacate the premises in {place}.",
 "There is a dispute over the will left by my father regarding distribution of property among {n1} and myself.",
 "{n1} encroached on the common passage in our colony in {place} blocking access to my house.",
 "I gave {amt} as advance for a property deal with {n1} but the deal fell through and he is not refunding the money.",
],

"criminal": [
 "{n1} assaulted me physically outside my house in {place} after a heated argument.",
 "My shop in {place} was robbed at night and goods worth {amt} were stolen.",
 "{n1} threatened to kill me over a property dispute and I am afraid for my safety.",
 "I was a victim of theft when {n1} stole my motorcycle parked outside my office in {place}.",
 "{n1} cheated me by promising a job and took {amt} from me but never provided the job.",
 "My neighbour {n1} attacked me with a weapon during a fight over parking space.",
 "{n1} kidnapped my relative and is demanding {amt} as ransom.",
 "Someone broke into my house in {place} last night and stole jewellery and cash worth {amt}.",
 "{n1} has been blackmailing me by threatening to leak my personal photos unless I pay {amt}.",
 "I want to file a complaint against {n1} for criminal intimidation and verbal threats.",
 "{n1} forged my signature on documents to claim my property fraudulently.",
 "My wife was harassed for dowry by her in-laws including {n1} and we want to file a case.",
 "{n1} caused grievous injury to my son during a fight near the market in {place}.",
 "A gang led by {n1} extorted money from shopkeepers in {place} threatening violence.",
 "I witnessed {n1} committing a hit and run accident near {place} and want to report it.",
],

"consumer": [
 "I bought a mobile phone from {comp} but it stopped working within a week and they refuse a refund.",
 "{comp} delivered a damaged product worth {amt} and is not accepting the return request.",
 "I paid {amt} to {comp} for a service that was never delivered as promised.",
 "The warranty claim for my refrigerator was rejected by {comp} despite a valid warranty card.",
 "{comp} charged me extra hidden fees of {amt} that were not disclosed at the time of purchase.",
 "I ordered furniture worth {amt} online from {comp} but received a completely different item.",
 "{comp} cancelled my flight booking without refund even though I paid {amt} in advance.",
 "The insurance company rejected my valid claim of {amt} citing false reasons.",
 "I received an expired food product from {comp} and fell ill after consuming it.",
 "{comp} is not honouring the buyback offer they promised at the time of sale.",
 "My laptop purchased from {comp} for {amt} has a manufacturing defect but they refuse free repair.",
 "{comp} overcharged me for a service that was supposed to be free under the promotional offer.",
 "I want to file a consumer complaint against {comp} for selling a counterfeit product worth {amt}.",
 "{comp} is delaying the refund of {amt} for a cancelled order for over two months now.",
 "The gym membership I paid {amt} for was cancelled without any notice or refund by the management.",
],

"family": [
 "My husband {n1} has been mentally and physically abusive and I want to file for divorce.",
 "I am seeking custody of my children after my separation from {n1}.",
 "{n1} is not paying maintenance for our children despite a court order.",
 "My wife {n1} left the house two years ago and I want to file for divorce on grounds of desertion.",
 "We are unable to resolve property disputes during our divorce proceedings with {n1}.",
 "{n1}, my mother-in-law, has been harassing me for dowry since my marriage.",
 "I want to claim alimony from my husband {n1} after our divorce was finalized.",
 "{n1} is denying me visitation rights to see my children after our separation.",
 "My in-laws including {n1} are pressuring me to leave my matrimonial home in {place}.",
 "I want to file a domestic violence case against my husband {n1} for repeated abuse.",
 "{n1} remarried without legally divorcing me and I want to take legal action.",
 "We need legal advice on child custody after my separation from {n1} in {place}.",
 "My husband {n1} is not providing financial support for our child's education and medical needs.",
 "{n1} and I are seeking mutual consent divorce and want guidance on the legal process.",
 "My father {n1} is not allowing me to marry the person of my choice and is threatening me.",
],

"labour": [
 "I was terminated from my job by {n1} without any notice period or valid reason.",
 "My employer {n1} has not paid my salary of {amt} for the last three months.",
 "{n1}'s company is not depositing my Provident Fund contributions as required by law.",
 "I was forced to resign by my manager {n1} under pressure and want to challenge this termination.",
 "My employer {n1} is not providing the bonus and overtime payment of {amt} that I am entitled to.",
 "{n1} dismissed me from my job during maternity leave which I believe is illegal.",
 "I am facing workplace harassment from my supervisor {n1} and want to file a formal complaint.",
 "My company run by {n1} has not issued my full and final settlement of {amt} after resignation.",
 "{n1} is not honouring the appointment letter terms regarding my designation and salary.",
 "I was injured at the workplace due to negligence by {n1} and need compensation.",
 "{n1} terminated my contract without paying the notice period salary of {amt}.",
 "My employer {n1} is forcing me to work overtime without additional payment as required by law.",
 "{n1} discriminated against me in promotion despite my eligibility and experience.",
 "I want to file a complaint with the Labour Commissioner against {n1} for unfair dismissal.",
 "My gratuity amount of {amt} has not been paid by {n1} even after 5 years of service.",
],

"cyber": [
 "My bank account was hacked and {amt} was transferred without my authorization.",
 "I received a phishing email pretending to be my bank and lost {amt} after entering my OTP.",
 "{n1} created a fake social media profile using my photos and is harassing me online.",
 "I was scammed of {amt} through a fraudulent online investment scheme.",
 "My online shopping account was hacked and {amt} worth of unauthorized purchases were made.",
 "{n1} is blackmailing me using private photos obtained after hacking my phone.",
 "I lost {amt} after clicking a fraudulent link received via SMS claiming to be from my bank.",
 "Someone created a fake profile of mine on a dating app and is asking money from people.",
 "My company's data was breached and {n1} is threatening to leak confidential information.",
 "I received a call from someone pretending to be a bank official who fraudulently transferred {amt} from my account.",
 "{n1} hacked my email account and sent inappropriate messages to my contacts.",
 "I was a victim of a UPI fraud where {amt} was debited from my account through a fake QR code.",
 "My identity was stolen online and {n1} used my documents to take a loan fraudulently.",
 "I am being cyberbullied and threatened online by {n1} through anonymous accounts.",
 "A fraudulent website cloned my company's identity and cheated customers of {amt}.",
],
}

def fill(template):
    return template.format(
        n1=random.choice(names),
        n2=random.choice(names),
        place=random.choice(places),
        amt=random.choice(amounts),
        comp=random.choice(companies)
    )

rows = []
for category, tlist in templates.items():
    # Generate 40 variants per template-set by reusing templates with random fills
    for _ in range(8):           # 8 passes
        for t in tlist:          # 15 templates each
            rows.append((fill(t), category))

random.shuffle(rows)

with open("/home/claude/LegalAI/data/legal_cases_dataset.csv", "w", newline="", encoding="utf-8") as f:
    writer = csv.writer(f)
    writer.writerow(["case_text", "category"])
    writer.writerows(rows)

print(f"Dataset generated: {len(rows)} rows across {len(templates)} categories")
for cat in templates:
    count = sum(1 for r in rows if r[1] == cat)
    print(f"  {cat}: {count} rows")
