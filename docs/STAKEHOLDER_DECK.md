# Stakeholder deck: content

The content of `docs/stakeholder_deck.pptx` (built in D3 once this text is approved). The audience is
stakeholders, not modellers. Each slide makes one point: a title that states it, at most four
bullets, at most one figure, and a speaker note. Every result is from `docs/PROJECT_SUMMARY.md` and
names the buildings it was measured on: **validation** (every choice was made there) or **test**
(scored once, at the end). Results are per cohort first, then the total. Where one model is named,
it is the best by validation, total times probability.

## Slide 1. Predicting school-age children per building, to add up to projects

- The aim: test whether detailed information on each building improves the prediction of
  children, so that building predictions can be added up to a project, a block of buildings
- Per building: the children in kindergarten, elementary school and high school
- Simulated Israeli neighborhoods stand in for building data that is not available yet
- Two models compared; both tested once, on buildings they had never seen

**Figure:** none.

**Speaker note:** The deck covers the question, the data, the two models, how well they do, where
they fail, and the next steps. Every result names its buildings: validation, where every choice was
made, or test, scored once at the end. A project here is a block of buildings, not the project type
of the next slide.

## Slide 2. We predict each building's children in three school-age groups

- Cohorts: kindergarten, ages 3 to 6; elementary, 7 to 12; high school, 13 to 18
- From the building: its number of apartments, their rooms, and its project type: urban renewal
  or a new area
- From its neighborhood: socioeconomic status, median age, household size, nearby daycares, and
  school status: existing, planned or none
- The output: a count per cohort, and the total of the three

**Figure:** none.

**Speaker note:** One building is one prediction; a project's count equals the sum of its
buildings' counts. Results come per cohort first, because each age group needs its own places; the
total follows.

## Slide 3. Simulated data replace building data we do not have yet, and give a known truth

- Children per building by age, and part of the building data, are not available yet
- The simulator is calibrated to urban neighborhoods in Israel and includes environment factors
  that may affect the number of children, such as daycares and schools
- A known truth lets each model be judged against what is achievable, not only against the other
  model
- Hidden local factors, as in real data, leave part of the counts unexplained

**Figure:** none.

**Speaker note:** The hidden factors, per building and per neighborhood, play the role of prices or
a reputation that attract families. Even a model that knew them would make errors, because who
lives in each apartment is partly chance.

## Slide 4. Children are generated per apartment, inside buildings, inside neighborhoods

- Neighborhood: socioeconomic status, median age, household size, daycares and school status,
  linked as in real neighborhoods
- Building: urban renewal or a new area; mid-rise or tower; apartments of 3 to 6 rooms
- Apartment: its rooms and its neighborhood set how many children live there and how old they are
- Hidden local factors per building and per neighborhood are not in the data

**Figure:** a three-box diagram, neighborhood to building to apartment, drawn on the slide in D3.

**Speaker note:** In the simulator, household size has the strongest effect on the number of
children. Larger
apartments hold more children; a new-area building holds more and younger children than an
urban-renewal one; older neighborhoods hold older children. By construction, the features explain
about 83% of the variance of a building's total; the rest is chance and the hidden factors.

## Slide 5. The data: 1,523 buildings in 150 neighborhoods

- 61,578 apartments; a typical building has 32, and the largest tenth have 80 or more
- Of all the children, about 28% are in kindergarten, 38% in elementary and 34% in high school
- About 63% of the buildings are urban renewal, the rest in new areas
- Split at random: 913 buildings to train, 305 to validate, 305 to test

**Figure:** `eda_overview.png` (drawn in D2): each cohort's count per building, and the apartments
per building.

**Speaker note:** Kindergarten is the smallest cohort mainly because it spans 4 years of age,
against 6 for each of the others. The split is random over buildings, so one neighborhood's
buildings appear in every part; the last slide returns to this.

## Slide 6. Children per apartment rise most with household size; the project type also matters

- A building's count grows with its apartments, so the figure shows children per apartment
- Per apartment, more children where households are larger, in every cohort: kindergarten from 0.11
  to 0.40 children, elementary from 0.16 to 0.50, high school from 0.15 to 0.40
- The share of large apartments shows no steady rise in any cohort: it is higher where
  socioeconomic status is higher, and there households are smaller
- New-area buildings hold more kindergarten and elementary children per apartment (0.32 and 0.37
  against 0.18 and 0.29) and fewer in high school (0.26 against 0.31): their children are
  younger; in total, 0.95 against 0.78

**Figure:** `eda_drivers.png` (drawn in D2): children per apartment, one panel per cohort and one
for the total, by household size, by the share of large apartments, and by project type.

**Speaker note:** These are plain readings of the data, before any model. Across buildings, apartment size is mixed up with the neighborhood, so its effect shows only inside the simulator (slide 4). The models also put
household size first (slide 14).

## Slide 7. Neighborhood features move together, so their separate effects are hard to tell apart

- Neighborhoods of lower socioeconomic status are younger and have larger households
- Daycares are somewhat more common in younger neighborhoods with larger households
- Neighborhoods with a school, existing or planned, are younger and have larger households than
  those without: about 3.2 to 3.3 people and a median age of 29 to 30, against 2.9 and 34
- New-area buildings are most common where a school is planned: 61% of the buildings, against 32%
  elsewhere; the project type is almost unrelated to socioeconomic status or median age

**Figure:** `eda_relations.png` (drawn in D2): how strongly each pair of features moves together.

**Speaker note:** When features move together, a model can predict well and still split the credit
among them unevenly. Keep this in mind for what drives a prediction (slide 14).

## Slide 8. Two models: each cohort on its own, or the total split into cohorts

- Both predict children per apartment: a building's count equals its apartments times its children
  per apartment
- Independent cohorts: one model per cohort, added up for the total
- Total times probability: one model for all the children, one for the cohorts' shares: a cohort's
  count equals the predicted total times the cohort's share
- Each tried with several methods, from regressions to boosted trees, with and without the size as
  the scale: 24 versions in all

**Figure:** none.

**Speaker note:** Total times probability splits each building's total into cohorts, so its cohorts
always add up to its total. Independent cohorts gives each age group its own model.

## Slide 9. Every choice was made on validation; the test buildings were scored once, at the end

- Tuning, on the 913 training buildings: each version tried 100 settings, each scored by 5-fold
  cross-validation
- Choosing, on the 305 validation buildings: the best version of each model by its error over the
  three cohorts
- Both best versions are boosted trees that scale with the number of apartments
- Testing: the two best refitted on the 1,218 training and validation buildings, scored once on the
  305 test buildings

**Figure:** none.

**Speaker note:** The error over the three cohorts is the root mean squared error in children per
building, pooled over the cohorts; it weighs large misses more. Uncertainty: 95% intervals from
1,000 resamples of whole neighborhoods. Nothing was changed after the test look.

## Slide 10. On test, the best model misses each cohort's count by 3.57 to 3.96 children per building, on average

- Average miss per building (test): kindergarten 3.76, elementary 3.96, high school 3.57 children;
  the total 8.56
- The error over the three cohorts (test): 5.74 children, 95% interval 4.74 to 6.77; on
  validation 4.91
- The other model scores 5.76 on test: the difference is within chance
- Kindergarten has the largest error relative to its count, on validation and test

**Figure:** none.

**Speaker note:** The average miss is in children. The error over the three cohorts is a root mean
squared error, which weighs large misses more, so it is higher than the average miss.

## Slide 11. The errors exceed chance alone; the data cannot say how much of the rest is avoidable

- Counting chance alone would leave an error of 2.94 for kindergarten, 3.55 for elementary and
  3.41 for high school (validation)
- The model's errors, measured the same way, are 4.58, 4.84 and 5.30: above counting chance in
  every cohort (validation)
- For the total, the unavoidable error lies between 5.7 and the model's own 10.6 (validation)
- Possible only in simulation: knowing each building's expected counts from its features gives an
  error of 4.879 over the three cohorts; the best model's 4.91 is 0.7% above it (validation)

**Figure:** none.

**Speaker note:** Counting chance: even a perfectly known expected count varies from building to
building. The rest is either local factors no feature records or model error, and the errors alone
cannot tell which. For the total: 5.7 if only counting chance is unavoidable, 7.2 with the extra
noise between households, up to 10.6 if the rest is unseen local factors (all root mean squared
errors, validation).

## Slide 12. Errors grow with the building's size, while the relative error falls

- Error from the smallest to the largest quarter of buildings, by predicted count (test):
  kindergarten 2.3 to 9.6, elementary 2.7 to 10.8, high school 2.6 to 7.9 children; the total 4.8 to 23.6
- The error relative to the count is higher in the smallest quarter than in the largest, in every
  cohort (validation and test)
- The five worst test buildings are large: 100.4 apartments on average against 41.9, all
  under-predicted in their total
- The largest, a test building of 240 children, was predicted 149.1

**Figure:** `size_groups.png`: the error by quarter of the predicted count, per cohort and the
total, validation and test.

**Speaker note:** Quarters are by the predicted count. On test, three of each quarter's 76
buildings carry 33 to 54% of its squared error, so the largest quarters rest on few buildings.

## Slide 13. On test the models under-predict, kindergarten most; on validation they do not

- On validation, no cohort is over- or under-predicted beyond chance
- On test, every cohort is under-predicted; beyond chance for kindergarten, by 1.04 children per
  building (95% interval 0.40 to 1.79), and for the total
- The test buildings hold more children: 10.9 kindergarten children per building on test against
  8.9 on validation
- One split cannot tell whether the models or the draw of the test buildings cause this

**Figure:** `bias.png`: over- or under-prediction per cohort and the total, validation and test.

**Speaker note:** Validation, where every choice was made, had no very large building: its largest
total was 133 children, against 240 on test.

## Slide 14. Household size drives the predictions most; the second driver depends on the cohort

- Shuffling household size raises the error by 3.99 children (test), at least four times any
  other feature
- Second, within each cohort (test): the project type for kindergarten and elementary, school
  status for high school
- The number of apartments ranks last as a feature (test), because it already sets the scale
- Without the size at all, the error rises by 1.84 for kindergarten, 2.24 for elementary and 1.76
  for high school (validation)

**Figure:** `importance.png`: the rise in error when each feature is shuffled, test.

**Speaker note:** Shuffling one feature breaks its link to the counts; the rise in error is its
importance. The size does not show there, because the prediction keeps each building's own size as
its scale. As the scale, it moves a building's total prediction by 12.0 children on average, more
than household size's 8.9 (validation). Over the three cohorts together, median age and the
project type are close seconds (test).

## Slide 15. One typical test building: its smaller households lower the prediction most

- A test building of 34 apartments: 21.3 children predicted, 16 true (independent cohorts)
- Its household size, 2.77 against an average of 3.16, lowers the prediction the most (test)
- The miss is almost all in elementary: 7.3 predicted against 2 true (test)

**Figure:** `waterfall_typical.png`: how each feature moves this building's prediction, per
apartment.

**Speaker note:** The building was chosen among the mid-sized ones for an error of the total close to
the median over the test part, 5.3 children. The figure
starts from the average rate per apartment and adds each feature's push: red raises the
prediction, blue lowers it.

## Slide 16. Next: model the shared building and neighborhood effects, and test on new neighborhoods

- Model building and neighborhood effects: about half of the total's error is shared by the whole
  building (54%, 95% interval 30 to 76; validation); it would also give each prediction a range
- Split by neighborhood: today's scores are for new buildings in known neighborhoods, and
  validation lacked a very large building (largest total 133, against 240 on test)
- Measure importance so that it includes the building's size: today 40 to 61% of the differences
  between predictions sit in the size and are left out (validation)
- Use the number of apartments as the scale only: its error is within 0.02 of the best versions'
  on validation, for a simpler model

**Figure:** none.

**Speaker note:** The limits: one random split, and one look at the test part. The scores hold for
new buildings in neighborhoods the models have seen. The data are simulated: calibrated to Israel,
but not real counts.
