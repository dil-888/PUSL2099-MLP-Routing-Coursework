# PUSL2099 Member 4 AI Tool Use Log

**Area:** Benchmarking, Evaluation and Visualization\
**AI tool:** ChatGPT\
**Contribution estimate:** 70% student contribution and 30% AI assistance, as self-reported by the student\
**Record date:** 14 December 2026

This log summarizes AI assistance used for Member 4 work, the student's direction and review, and the evidence checked. The 70/30 estimate is the student's own estimate; it is not an independently measured allocation of effort or code. The companion `PUSL2099_Member4_AI_Tool_Use_Log_Full_Transcript_EN.pdf` contains the 48 user-assistant turns available in the referenced project conversation in their original language. It does not include inaccessible Work-chat turns or reveal the contents of uploaded attachments.

## Activity log

### 1. Task scope and safe branch work

- **Student direction:** Continue Member 4 work on `feature/benchmarking`; preserve unfinished work; do not alter `main` or other members' files; do not commit, push, open a pull request or merge without explicit permission.
- **AI assistance:** Inspected the repository, branch state, Member 4 files and shared interfaces; kept the requested work within Member 4 implementation and evidence files.
- **Student review:** The student supplied the repository and branch, clarified scope, asked for progress in Sinhala, and retained control over GitHub changes.

### 2. Dependency and test support

- **Student direction:** Investigate installing PyTorch, Matplotlib and pytest after the project terminal could not reach PyPI; check the available local Python environment.
- **AI assistance:** Investigated safe installation options and supported the existing Python 3.12 virtual environment. No security restriction was bypassed and no external package download was staged through an unapproved route.
- **Verification:** The project test suite was run with the existing `.venv312` environment. The latest reported run during continuation completed with **100 passed in 16.37 seconds**.

### 3. Benchmark and visualization implementation

- **Student direction:** Compare the five optimizers, evaluate held-out classification and routes, export result records, create graphs and explain the outcomes.
- **AI assistance:** Implemented and refined Member 4 benchmark orchestration, reproducibility controls, result export, plotting and focused tests against the shared model, optimizer, training and routing interfaces.
- **Verification covered by the project tests:** Mock tests exercise optimizer/model separation, controlled initial parameters and sample order, held-out evaluation, route aggregation and output schemas.

### 4. Experimental results and report analysis

- **Student direction:** Analyze the generated CSVs and configuration, review all six graphs, identify the best optimizer from the saved results and prepare coursework-ready analysis.
- **AI assistance:** Compared test accuracy, training time, route validity, mean route distance and relative gap; reviewed the saved experiment configuration and plots; prepared English report text and a separate AI-assisted work report.
- **Result summary from the saved experiment:** AdaGrad had the highest test accuracy (**86.60%**) and lowest test loss (**0.4092**). SGD with Momentum had the lowest mean predicted route distance (**874.25**) and mean relative gap (**+2.83%**). All five optimizers produced **15/15 valid routes**. Plain SGD had the shortest recorded training time (**24.94 seconds**).
- **Run limitation:** These are results from the saved five-optimizer run dated 11 December 2026. It used one seed and was not retrained during the 14 December evidence update. The plots were copied from the saved outputs; that refresh did not create independent experimental runs.

### 5. Issue tracking and task evidence

- **Student direction:** Compare Member 4 work with GitHub Issue #4, complete remaining verifiable tasks, and avoid making unapproved Git changes.
- **AI assistance:** Matched issue items against repository code, test results, saved outputs and documentation. Only evidence-backed completed items were prepared for checking. Team approval, lecturer clarification, final integration and review tasks were not represented as complete.
- **Screenshots/evidence:** Collected unchanged copies of the six generated benchmark plots in `report/screenshots/member4/`, with a README identifying them as result plots. They are not screenshots of the VS Code or terminal session.

### 6. Review of shared planning documents

- **Student direction:** Read the three planning documents in PR #5 and record Member 4 notes without making team decisions on behalf of the group.
- **AI assistance:** Reviewed `docs/LECTURE_BASED_TECHNICAL_REVIEW.md`, `docs/REVISED_DEVELOPMENT_PLAN.md` and `docs/SHARED_INTERFACE_AGREEMENT.md`, compared the Member 4 interfaces against the implementation, and documented observations and questions in `docs/MEMBER_4_PLANNING_REVIEW_NOTES.md`.
- **Review boundary:** PR #5 is merged, but the available GitHub review-submission list contained no formal reviews. The shared agreement has a version/footer mismatch and records final team confirmation as pending. The notes identify these matters for team discussion; they do not claim agreement or lecturer approval.

### 7. Follow-up evidence update

- **Date:** 14 December 2026.
- **AI assistance:** Added the planning review notes, copied the six saved plots into the evidence folder, and updated this log to include the work and verification from this continuation.
- **Uncertainty handling:** No repeated-seed runs were performed. Consequently, uncertainty intervals and error bars are not available and are not claimed. The conditional uncertainty-indicator requirement is not applicable to this single-run result set.

## Verification and limitations

- **Tests:** Latest reported project suite result: **100 passed in 16.37 seconds**, using the existing Python 3.12 environment. This is a test-suite result, not a second model experiment.
- **Benchmark:** Five optimizers completed in the saved single-seed run; 15 routes per optimizer were valid. No statistical significance or universal optimizer superiority is established.
- **Evidence:** Six result plots were collected from saved outputs. They were not newly produced by retraining for this log update.
- **Transcript:** The companion transcript preserves 48 turns from the referenced conversation, in its original language. Attachments appear as placeholders in the export; their image/file contents were not available for review. A separate Work conversation was not available in the referenced thread. Any additional AI sessions used by the student should be disclosed separately if required by the coursework.
- **Academic attribution:** The student directed the task, supplied project context, chose requirements and reviewed work. AI contributed code, tests, analysis and report text. The stated 70/30 split is the student's estimate, not an audit.
- **Open coordination:** Final team confirmation, lecturer clarification where required, cross-member integration and review remain for the team to resolve through agreement.

## Companion evidence

- `PUSL2099_Member4_AI_Tool_Use_Log_Full_Transcript_EN.pdf` - transcript export of the accessible referenced conversation.
- `PUSL2099_Member4_AI_Assisted_Work_Report_EN.pdf` - separate English report of AI-assisted work.
- `screenshots/member4/` - six saved benchmark result plots.
- `../docs/MEMBER_4_PLANNING_REVIEW_NOTES.md` - Member 4 review notes on the three planning documents.
