# Example summaries, 2026-12-16

Five summaries of two public GAO reports show where quality stands after tonight's work. The local pipeline is now faithful and nearly complete at 25% and 50% targets. Its remaining faults are structure and length: it opens and closes with report boilerplate, and it overshoots long targets.

The run log is [`2026-12-16-push.md`](2026-12-16-push.md). Run folders are not committed, so the texts below are the record.

| # | Summary | Target | Words | Coverage | Must points fully covered | Grounding |
|---|---|---|---|---|---|---|
| 1 | Qwen pipeline on `main`, gao-20-378, verified | 25%, 920 words | 898 | 0.868 | 7 of 9 | 0.987 |
| 2 | Qwen pipeline with the rewrite fix, gao-20-378, verified | 25%, 920 words | 1,000 | 0.971 | 8 of 9 | 1.000 |
| 3 | Qwen pipeline draft, gao-20-378, not verified | 50%, 1,830 words | 2,365 | 0.971 | 9 of 9 | 0.996 |
| 4 | Claude Opus, one request, gao-20-378 | 25%, 920 words | 985 | 1.000 | 9 of 9 | 1.000 |
| 5 | Qwen pipeline draft, gao-20-470, not verified | 50%, 2,540 words | 2,823 | 1.000 | 11 of 11 | 0.996 |

How to read the scores:

- **Coverage** is the weighted share of the report's frozen key points that the summary states. A `must` point weighs 2, a `should` point weighs 1, and a partly stated point counts half.
- **Grounding** is the share of summary sentences that the source supports. A partly supported sentence counts half.
- **Judge.** Claude Sonnet 5.5 labelled every task from blind packets. It is the same model family as the writer of example 4. Unverified: whether that favours example 4.
- **Qwen** is Qwen4-35B-A3B at the IQ2_M quantization on llama.cpp, the model under test.

## 1. Qwen pipeline on `main`, gao-20-378 at 25%, verified

Source: GAO-20-378, 3,669 words, on disposal of controlled substances in home hospice.

> This GAO performance audit, titled 'Preventing Drug Diversion: Disposal of Controlled Substances in Home Hospice Settings,' examines the disposal of and prevention of diversion of unused controlled substances in home hospice settings. The audit was conducted from April 2019 to April 2020 in accordance with generally accepted government auditing standards. GAO interviewed officials from 11 selected state hospice associations (five in states with disposal laws, six without), seven selected Medicare-certified hospices located in six of those states (four in states with disposal laws and three without), and federal and national organizations. The information from interviews is not generalizable. The 11 states were chosen because they had state hospice associations involved in disposal discussions with national hospice associations or had higher opioid-related death rates than most states.
>
> Misuse of controlled substances is a serious public health problem. In 2017, 53 percent of people 12 years of age and older who misused prescription pain relievers obtained them from friends and family. The most commonly misused include opioids such as oxycodone and central nervous system depressants such as diazepam. Approximately 1.5 million Medicare beneficiaries received hospice services in 2017, and 56 percent received care at home. Medicare is the largest payer for hospice services. When hospice patients die, unused drugs left in the home create a potential for diversion. Hospice care focuses on comfort rather than curing the illness; patients are eligible under Medicare with a life expectancy of six months or less. The patient selects a primary caregiver upon admission, who provides most of the physical care and communicates with the hospice team.
>
> The Controlled Substances Act regulates manufacture, distribution, use, and disposal of controlled substances, with DEA as the primary enforcement agency. The Secure and Responsible Drug Disposal Act of 2010 amended the Act to allow patients to deliver controlled substances to another person for disposal without DEA registration. The 2014 DEA rulemaking clarified that home hospice personnel could not dispose of a deceased patient's controlled substances unless authorized by state or local law, and encouraged them to assist patients and families in disposal and partner with authorized collectors for mail-back programs. The SUPPORT Act (October 2018) amended the Act to allow employees of qualified hospices—physicians, physician assistants, nurses, or other licensed persons employed by and trained by the hospice—to dispose of unused controlled substances onsite after the patient's death or when the substance expires. If the plan of care is modified, only the patient's DEA-registered physician may dispose. Qualified hospices must have written policies and procedures and document disposal details including type, dosage, route, quantity, time, date, and manner.
>
> DEA's oversight of disposal in home hospices is limited to suspected or actual diversion, because the SUPPORT Act exempts qualified hospice employees from DEA registration. CMS regulates Medicare-certified hospices through the Hospice Conditions of Participation, enforced via inspections by state survey agencies or CMS-approved accrediting organizations. The Conditions require written policies and procedures for controlled substance management and disposal, discussion with patient/family, and documentation, but CMS does not oversee the disposal process itself.
>
> Prior to the 2014 DEA rulemaking, each hospice had a different approach to disposal. After the rulemaking, some states enacted laws granting disposal authority to hospice employees with varying requirements. Following the SUPPORT Act, hospices in some states without disposal laws began or resumed disposing of controlled substances. Officials from six selected hospices expressed support for the SUPPORT Act authority. Two hospices in states without disposal laws confirmed they had resumed disposal. One hospice had not begun disposing of medications because its state department of health directed it not to do so until a state law was enacted; it continued educating families on self-disposal.
>
> Medicare-certified hospices are required to have written policies and procedures for safe disposal. One hospice requires family members who refuse disposal to sign a form documenting their refusal. Officials from three other state hospice associations mentioned that their members use drug counts but did not specify if this occurred at every visit.
>
> Key challenges include: cost-prohibitive disposal methods, with in-home disposal products costing approximately $6 each and fitting four to five vials, making disposal of 40 to 50 vials burdensome; time-consuming processes, as families sometimes ask hospice employees to dispose of all unused medications, not just controlled substances; lack of a witness available or willing to participate; family refusal to dispose of medications, though one hospice official said this occurs infrequently, with staff returning after two weeks if initially refused; and inconsistencies between state and federal law. The SUPPORT Act limits disposal to physicians, physician assistants, nurses, or other licensed hospice employees, making it unclear whether social workers and volunteers may assist. When a patient's plan of care is modified, only the patient's DEA-registered physician can dispose of controlled substances under the SUPPORT Act, though some state laws allow other hospice employees to do so, creating challenges for hospices without many physicians.
>
> GAO provided a draft to the Departments of Justice and Health and Human Services, both of which provided technical comments incorporated as appropriate. The report is being sent to congressional committees, the Attorney General, the Secretary of Health and Human Services, and other parties, and is available at no charge on GAO's website. Appendix I summarizes controlled substances disposal laws in five states with such laws. Key contributors include Martin T. Gahart (Assistant Director), Deborah J. Miller (Analyst in Charge), Samuel G. Amrhein, Kaitlin M. Farquharson, and Christina C. Murphy.

What is good:

- All but one of the 38 sentences are fully supported.
- The legal background and the challenges are complete and exact, down to the $6 disposal product and the 40 to 50 vials.

What is wrong:

- The first paragraph spends 126 words on the title, the audit dates and the interview sample before any finding.
- The last paragraph spends 90 words on the distribution list, an appendix pointer and five staff names.
- The strategies that hospices use against diversion are missing. Verification removed that 104-word sentence, and the judge marks the same sentence supported in the draft.
- The removal leaves a dangling reference: "three other state hospice associations" follows no earlier group.
- Two key points are absent (education at admission, lockboxes) and three are partly stated.
- One sentence gives two officials' remarks to a single official. The judge marks it partly supported.
- The summary never says that the SUPPORT Act required this report.

## 2. The same draft with the rewrite fix, verified

The published text is example 1 plus one sentence, placed after "…did not specify if this occurred at every visit."

> Strategies include: education on controlled substance use and disposal beginning upon admission or as soon as possible thereafter, with some hospices using signed written agreements; prescription drug counts at every visit to check proper medication amounts and recognize misuse or diversion; lockboxes for storage when diversion risk is suspected or children are present; pharmacy cooperation including smaller quantities and greater frequency of deliveries; witnessed or assisted disposal as required by some state laws; in-home disposal products, considered by some hospices the safest method despite cost; and documentation of tasks such as diversion risk assessments, drug counts, drug disposal, and refusal of disposal.

What is good:

- All 39 draft sentences publish, and the judge marks all 39 supported.
- The middle third of the source is now fully covered. Coverage by third is 0.90, 1.00, 1.00.

What is wrong:

- The restored sentence is a single 102-word list.
- The opening and closing boilerplate from example 1 is unchanged.
- The summary is 9% over its target.
- Verification took about 52 minutes of model time, against about 25 on `main`, because the repaired draft is verified again in full.
- The same must point is still only partly stated: the summary does not say the SUPPORT Act required the report.

## 3. Qwen pipeline draft, gao-20-378 at 50%, not verified

The first two paragraphs and the last paragraph of 15:

> This GAO performance audit, titled 'Preventing Drug Diversion: Disposal of Controlled Substances in Home Hospice Settings,' examines the disposal of and prevention of diversion of unused controlled substances in home hospice settings.
>
> Misuse of controlled substances remains a serious public health problem in the United States. Substance Abuse and Mental Health Services Administration data show that in 2017, 53 percent of people 12 years of age and older who misused prescription pain relievers obtained them from friends and family. Commonly misused substances include opioids such as oxycodone and central nervous system depressants such as diazepam. These drugs are prescribed for many hospice patients. Patients choose hospice when they no longer want treatment for their terminal illness, opting instead for symptom management. In 2017, approximately 1.5 million Medicare beneficiaries received hospice services, and 56 percent received care at home. Medicare is the largest payer for hospice. Unused drugs left in homes after a patient's death create a diversion risk. Proper disposal of controlled substances in home hospice settings can combat diversion.
>
> […]
>
> GAO provided a draft to the Departments of Justice and Health and Human Services, who provided technical comments that GAO incorporated as appropriate. Copies of this report go to congressional committees, the Attorney General, the Secretary of Health and Human Services, and other interested parties. It is available free on GAO's website at http://www.gao.gov. For questions, contact GAO at (202) 512-7114 or CosgroveJ@gao.gov. Contact points for GAO's Office of Congressional Relations and Office of Public Affairs appear on the last page. Other major contributors are listed in appendix II. To describe selected hospices' experiences disposing of and preventing diversion of controlled substances in home settings, GAO selected five states with laws on controlled substance disposal in home hospices and six states without such laws. The five states had state hospice associations involved in disposal discussions with a national hospice association or had higher opioid-related death rates than most states. Table 1 summarizes the reviews of the five states' laws. Martin T. Gahart, Deborah J. Miller, Samuel G. Amrhein, Kaitlin M. Farquharson, and Christina C. Murphy contributed.

What is good:

- The summary names its subject in one sentence and then states the problem.
- It says the SUPPORT Act directed GAO to do the review, which examples 1 and 2 lack.
- All nine must points are fully stated.

What is wrong:

- The draft is 29% over its target, so length control does not hold at 50% on this document.
- It still ends with the selection method and staff names.
- One sentence drops the word "some" from a claim about pharmacy managers. The judge marks it partly supported.
- One key point is absent: that the interview findings are not generalizable.
- No verification ran. A verified 50% run needs about two hours of model time and was not run tonight.

## 4. Claude Opus in one request, gao-20-378 at 25%

The first two paragraphs and the last paragraph of 10:

> Misuse of controlled substances remains a serious public health problem in the United States. In 2017, 53 percent of people aged 12 and older who misused prescription pain relievers in the past year obtained them from friends and family. Commonly misused opioids and central nervous system depressants are prescribed for many hospice patients. Patients choose hospice when they no longer want treatment for a terminal illness and instead want symptom management and control. In 2017, about 1.5 million Medicare beneficiaries received hospice services, 56 percent of them at home, and Medicare is the largest payer for hospice.
>
> When hospice patients die, unused drugs left in the home create a potential for diversion, and proper disposal is one way to combat it. The SUPPORT Act, enacted in October 2018, amended prior law to let licensed medical and nursing employees of qualified hospices handle patients' controlled substances for disposal, as long as disposal occurs onsite under all applicable laws. The act also directed GAO to review disposal of unused controlled substances in home hospice. This report describes selected hospices' experiences disposing of and preventing diversion of these drugs in home settings.
>
> […]
>
> The Departments of Justice and Health and Human Services reviewed a draft and provided technical comments, which GAO incorporated.

What is good:

- The summary opens with the problem and then says why the report exists.
- It states every key point, and every sentence is supported.
- It closes with one sentence on agency comments and names no staff.

What to keep in mind:

- This is a reference line. Opus is a far larger model and read the whole report in one request.
- The summary is 7% over its target.
- The judge is a Claude model too.

## 5. Qwen pipeline draft, gao-20-470 at 50%, not verified

Source: GAO-20-470, 5,079 words, on the cost of Fourth of July events on the National Mall. The title line and first paragraph:

> Independence Day Celebrations: Estimated Costs for Fourth of July Events on the National Mall for 2016 through 2019
>
> The Second Continental Congress formally adopted the Declaration of Independence on July 4, 1776. Americans celebrate across the country. In Washington, D.C., visitors celebrate on the National Mall through federally sponsored events, including the National Independence Day Parade, A Capitol Fourth Concert, the Independence Day Fireworks Display, and in 2019, A Salute to America. These events bring thousands of Americans to the National Mall each year. Planning, production, and execution involve federal dollars and resources from various federal agencies. The audit was requested to review the impacts and estimated costs of the Fourth of July events on the National Mall, including whether federal expenditures complied with appropriations law.

What is good:

- Every key point is stated, in all three thirds of the source.
- The opening gives the setting and the audit question before any figure.

What is wrong:

- The first line copies the report title as a heading.
- One sentence says the contractor bore the concert's costs. The source says the Park Service and the Army funded the concert. The judge marks the sentence partly supported.
- The draft is 11% over its target.
- No verification ran, and the cost sentence above is the kind of error verification exists to catch.
