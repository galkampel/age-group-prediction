# Project summary: predicting school-age children per building

This document explains the project end to end: the task, the simulated data, the preprocessing, the
models, how they were tuned and evaluated, what the results say, and what to do next. It is written
for a technical reader who is new to the repository.

## 1. Task and settings

The task is to predict, for each residential building, how many children it holds in each of three
school-age cohorts (kindergarten, elementary, high school), from the building's and its
neighborhood's characteristics. The data are simulated, so the generating process is known and
every model can be judged against it. The number of apartments is part of the data and is also
the natural exposure (the building's size).

| Setting | Value |
|---|---|
| Unit of prediction | building |
| Targets | `n_kindergarten`, `n_elementary`, `n_highschool` (counts per building; no total column) |
| Neighborhoods | 150 |
| Buildings | 1,523 |
| Apartments | 61,578 |
| Split | random over buildings: 913 train / 305 validation / 305 test (about 60 / 20 / 20 %) |

## 2. Data generation process

The generating process follows how children are housed: children live in apartments, apartments
are in buildings, and buildings are in neighborhoods. Each level has its own role.

- **Neighborhood: the context.** Socioeconomic status (SES), median age, average household size,
  nearby daycares and school status describe the area. They are linked as in real neighborhoods:
  SES shapes the population's age and household size, the daycares follow the population and its
  purchasing power, and the schools follow the population. Every building in a neighborhood shares them. They shape both the apartments built
  there and the families who live in them.
- **Building: the level we predict.** Each neighborhood has a random number of buildings. A
  building is either urban renewal or in a new area (its project type), following the
  neighborhood's age and school status. It either keeps its neighborhood's usual mid-rise form or
  is a tower, more often in a new area, and that sets its typical number of apartments. Its mix
  of apartment sizes (3 to 6 rooms) leans toward larger apartments where SES is higher, slightly
  toward larger ones where households are larger, and toward smaller ones in larger buildings. A building's count per cohort is the sum over its
  apartments.
- **Apartment: where the children are generated.** An apartment's rooms and its neighborhood set
  how many children live there and how old they are. The number of children follows how far
  the neighborhood's household size lies above that of a household without school-age children.
  Larger apartments hold more children, but where households are large the small apartments hold
  many children too. The children are older in larger apartments and in older neighborhoods, and
  younger near daycares and where a school is planned. A new-area building holds more and younger
  children than an urban-renewal one.

Hidden values act at two places, and none of them is in the dataset. Three values per
neighborhood, and a building's type and size deviation, shape the buildings (section 2.2). They
reach the children only through the project type and the room counts, which are observed. Two
effects per building and one per neighborhood shape the children (section 2.3): they make
apartments in the same building or neighborhood more alike than their features explain, as
unmeasured local factors do in real data. The three effects are drawn independently of every feature and of each
other, so they add unexplained variation, not confounding.

The whole draw is reproducible from one seed (42). The steps below follow the order of the draws.
Throughout, $j$ indexes neighborhoods, $b$ buildings and $i$ apartments.

### 2.1 Neighborhoods: the context

There are 150 neighborhoods, calibrated to urban neighborhoods in Israel. Five values describe each
one, drawn in this order: the population first, then the facilities that follow it. The formulas
are centered on a **reference neighborhood**: SES 0, median age 31 and household size 3.18.

**SES** $S_j$ is the neighborhood's socioeconomic level on a national index, in standard
deviations from the national average; negative values are poorer neighborhoods.

$$
S_j = \mathrm{clip}\big(\mathcal N(\mu=0,\ \sigma^2=1^2),\ \min=-2.5,\ \max=2.5\big)
$$

**Median age** $M_j$ is the median age of all the residents, children included, so a neighborhood
with many children is young. It rises by 3.5 years per SES unit: in Israel the lowest-SES
neighborhoods are largely Haredi and Arab communities with large, young families.

$$
M_j = \mathrm{clip}\big(31 + 3.5\,S_j + \varepsilon^{M}_j,\ \min=16,\ \max=50\big),
\qquad
\varepsilon^{M}_j \sim \mathcal N(\mu=0,\ \sigma^2=4.5^2)
$$

**Average household size** $H_j$ is the mean number of people per home, adults and children
together.

$$
H_j = \mathrm{clip}\big(3.18 - 0.06\,(M_j - 31) - 0.20\,S_j + 0.18\,(S_j^2 - 1) + \varepsilon^{H}_j,\ \min=1.8,\ \max=6.5\big),
\qquad
\varepsilon^{H}_j \sim \mathcal N(\mu=0,\ \sigma^2=0.30^2)
$$

The squared term is centered on its mean, 1 (SES has mean 0 and standard deviation 1), so 3.18 is
the mean household size; an SES-0 neighborhood of median age 31 has 3.0. Household size falls
with median age: children both lower the median age and enlarge the households, and old neighborhoods hold couples whose children have left and people living alone.
Directly and through the median age, SES shifts the household size by
$-0.41\,S_j + 0.18\,(S_j^2 - 1)$, which is lowest near SES 1.1. This is a reverse-J: steep at the bottom
(the large Haredi and Arab families), with a slight rise at the top (well-off family
neighborhoods, against mid-SES ones with more singles and couples).

**Daycares within 500 m** $D_j$:

$$
D_j \sim \mathrm{Poisson}\Big(\lambda = \exp\big[1.07 + 0.30\,(H_j - 3.18) + 0.35\,S_j - 0.03\,(M_j - 31)\big]\Big)
$$

The reference neighborhood expects $e^{1.07} \approx 2.9$ daycares. Demand multiplies the count by
$e^{0.30} \approx 1.35$ per person of household size and by $e^{-0.3} \approx 0.74$ per ten more
years of median age (fewer toddlers); purchasing power multiplies it by $e^{0.35} \approx 1.42$
per SES unit. At the bottom
of the SES scale the two roughly cancel: the largest households have the least purchasing power.

**School status** $Z_j$ is existing, planned or none, with probabilities proportional to three
weights:

$$
P(Z_j = z) = \frac{\psi_{jz}}{\psi_{j,\text{existing}} + \psi_{j,\text{planned}} + \psi_{j,\text{none}}}
$$

$$
\psi_{j,\text{existing}} = 0.585\,e^{0.8\,(H_j - 3.18)},
\qquad
\psi_{j,\text{planned}} = 0.185\,e^{-0.08\,(M_j - 31)},
\qquad
\psi_{j,\text{none}} = 0.230
$$

In the reference neighborhood the probabilities are exactly 58.5%, 18.5% and 23.0%. Schools are built
where the children are: against none, each person of household size multiplies the odds of an
existing school by $e^{0.8} \approx 2.23$, and a median age ten years younger multiplies the odds
of a planned school by the same $e^{0.8} \approx 2.23$, because young neighborhoods are often new
ones that are still growing.
SES does not enter, because schools are public.

The five values are correlated: low-SES neighborhoods are younger and have larger households. A
model therefore separates their effects less easily than if they were independent.

### 2.2 Buildings: count, project type, size and room mix

A building is described by its project type, its number of apartments and their split over room
counts.

**Buildings per neighborhood** only sets how much data each neighborhood contributes (at least
one, and ten on average):

$$
B_j = 1 + \mathrm{Poisson}(\lambda=9)
$$

**Three hidden neighborhood values.** The plan $\kappa_j$ is how far the neighborhood as a whole is
being renewed rather than newly built. The tower propensity $\rho_j$ is how far it leans toward
high-rise building beyond its features, so towers cluster in some neighborhoods. The texture
$\tau_j$ shifts the size of all the neighborhood's buildings on the log scale, because they were
mostly built in the same period and under the same rules; one standard deviation is a factor of
$e^{0.25} \approx 1.28$.

$$
\kappa_j \sim \mathcal N(\mu=0,\ \sigma^2=3.0^2),
\qquad
\rho_j \sim \mathcal N(\mu=0,\ \sigma^2=1.0^2),
\qquad
\tau_j \sim \mathcal N(\mu=0,\ \sigma^2=0.25^2)
$$

The median age enters in decades:

$$
\tilde M_j = \frac{M_j - 31}{10}
$$

The **project type** $Y_b$ is observed: urban renewal (an old building replaced by a new one) or a
new area.

$$
P(Y_b = \text{renewal}) = \mathrm{logistic}\big(1.2 + 1.0\,\tilde M_j
+ 1.0\,\mathbb 1\lbrace Z_j = \text{existing}\rbrace
- 2.0\,\mathbb 1\lbrace Z_j = \text{planned}\rbrace + \kappa_j\big),
\qquad
\mathrm{logistic}(x) = \frac{1}{1 + e^{-x}}
$$

Renewal happens in older, built neighborhoods: the odds multiply by $e^{1.0} \approx 2.72$ per ten
years of median age and again with an existing school, and by $e^{-2.0} \approx 0.14$ with a
planned school, which marks a new area. The plan's large spread makes most neighborhoods mostly
renewed or mostly new. About 64% of the buildings are urban renewal. There is no SES term: the
project type is the one building value that does not follow SES.

The hidden **building type** $T_b$ is 1 for a tower and 0 for a texture building, the
neighborhood's usual mid-rise:

$$
P(T_b = 1) = \mathrm{logistic}\big(-1.6 + 0.7\,S_j
- 1.0\,\mathbb 1\lbrace Y_b = \text{renewal}\rbrace + \rho_j\big)
$$

A new-area building at SES 0 with $\rho_j = 0$ is a tower with probability
$\mathrm{logistic}(-1.6) \approx 17\%$. The odds multiply by $e^{0.7} \approx 2.01$ per SES unit
(towers pay off where land is expensive), by $e^{-1.0} \approx 0.37$ in urban renewal (it keeps
the texture) and by $e^{1.0} \approx 2.72$ per standard deviation of $\rho_j$.

**Apartments per building** $A_b$:

$$
A_b = \mathrm{clip}\Big(\mathrm{round}\big(m_b\,e^{\tau_j + \varepsilon^{A}_b}\big),\ \min=8,\ \max=160\Big),
\qquad
m_b = \begin{cases} 30 & \text{if } T_b = 0 \\ 90 & \text{if } T_b = 1 \end{cases},
\qquad
\varepsilon^{A}_b \sim \mathcal N(\mu=0,\ \sigma^2=0.15^2)
$$

A texture building has a median of 30 apartments (6 to 10 floors), and a tower has three times as
many. The deviations multiply the size, because building sizes are right-skewed. The building's
own hidden deviation $\varepsilon^{A}_b$ has a smaller standard deviation than the neighborhood's
shift $\tau_j$ (0.15 against 0.25), so buildings of the same type differ more between
neighborhoods than inside one. A building's size therefore says something about its
neighborhood: large buildings are more common where SES is high and in new areas. The size is
also the models' exposure (section 4); section 7.3 returns to its importance as a feature.

**Room mix.** Each building splits its apartments over 3, 4, 5 and 6 rooms. Household size enters
on the scale used again in section 2.3, and the tilt $q_b$ says how far the building leans toward
large apartments:

$$
\tilde H_j = \frac{H_j - 3.18}{0.75},
\qquad
q_b = 0.35\,S_j + 0.10\,\tilde H_j - 0.32\,\log\frac{A_b}{30}
$$

The tilt is zero for a building of 30 apartments in the reference neighborhood. Its three terms:

- **SES** has the widest range, from $-0.875$ to $0.875$ over the SES scale: apartment size is
  bought.
- **Household size** is weak: a household size of 4.5 adds only 0.18. In the poorest
  neighborhoods, which have the largest households, the SES term outweighs it, so large
  households live in small apartments there: crowding.
- **Building size.** Large buildings are planned with small units. A building twice the texture
  median lowers the tilt by $0.32 \log 2 \approx 0.22$, and a typical tower lowers it by
  $0.32 \log 3 \approx 0.35$, as much as one SES unit adds. Towers are more common at high SES,
  so there this term takes back part of the SES term.

The tilt rotates the base shares around 4 rooms:

$$
\tilde\omega_{br} = \pi_r \exp\Big(q_b\,\frac{r - 4}{2}\Big),
\qquad
(\pi_3, \pi_4, \pi_5, \pi_6) = (0.30,\ 0.41,\ 0.24,\ 0.05),
\qquad
\omega_{br} = \frac{\tilde\omega_{br}}{\sum_{r'=3}^{6} \tilde\omega_{br'}}
$$

$\omega_{br}$ is the expected share of $r$-room apartments in building $b$. $e^{q_b}$ multiplies
the 6-room weight and $e^{-q_b/2}$ the 3-room weight. At $q_b = 0.35$, a building of 30 apartments
at SES 1 and household size 3.18, the multipliers are 0.84, 1, 1.19 and 1.42, and the shares become
25%, 40%, 28% and 7%.

A multinomial draw turns the expected shares into room counts $A_{br}$ that sum to $A_b$:

$$
(A_{b3},\ A_{b4},\ A_{b5},\ A_{b6}) \sim \mathrm{Multinomial}(A_b,\ \boldsymbol\omega_b)
$$

### 2.3 Apartments: children and their ages

$R_i$ is the number of rooms of apartment $i$. Children are generated per apartment in two steps,
how many and then how old. Inside one building the apartments differ only in their rooms. The
apartments are not in the data, only their counts by rooms and their cohort sums per building.
Besides $\tilde M_j$ and $\tilde H_j$ (section 2.2), three values enter:

$$
L_j = \log\frac{H_j - 1.7}{3.18 - 1.7},
\qquad
c_i = R_i - 4,
\qquad
\mathrm{sat}(D_j) = 1 - e^{-D_j/3}
$$

The household size of a neighborhood without children aged 3 to 18 is set at 1.7 (singles,
couples, and families with younger or older children). $H_j - 1.7$ is the excess over such a
household, and $L_j$ is its log relative to the reference neighborhood's $3.18 - 1.7 = 1.48$ people.
The daycare saturation rises from 0 toward 1, and 3 daycares already reach 63% of the maximum.

**Total children per apartment.** A hidden effect per building and one per neighborhood stand for
what attracts families and is not measured, such as a building's prices or a neighborhood's
reputation:

$$
u_b \sim \mathcal N(\mu=0,\ \sigma^2=0.18^2),
\qquad
w_j \sim \mathcal N(\mu=0,\ \sigma^2=0.14^2)
$$

One standard deviation multiplies the expected count of every apartment below it by
$e^{0.18} \approx 1.20$ (the building) and $e^{0.14} \approx 1.15$ (the neighborhood). The
apartment's expected count $\mu_i$ and its count $N_i$:

$$
\begin{aligned}
\log \mu_i ={}& -0.81
+ 0.43\,\mathbb 1\lbrace R_i = 4\rbrace + 0.76\,\mathbb 1\lbrace R_i = 5\rbrace
+ 0.89\,\mathbb 1\lbrace R_i = 6\rbrace
+ 1.0\,L_j - 0.15\,c_i\,L_j \\
&+ 0.12\,\mathrm{sat}(D_j)
+ 0.10\,\mathbb 1\lbrace Z_j = \text{existing}\rbrace
+ 0.04\,\mathbb 1\lbrace Z_j = \text{planned}\rbrace
- 0.06\,\tilde M_j
+ 0.20\,\mathbb 1\lbrace Y_b = \text{new area}\rbrace + u_b + w_j
\end{aligned}
$$

$$
N_i = \min\big(N^{*}_i,\ 10\big),
\qquad
N^{*}_i \sim \mathrm{NB2}\big(\text{mean}=\mu_i,\ \phi=3\big),
\qquad
\mathrm{Var}(N^{*}_i) = \mu_i + \frac{\mu_i^2}{3}
$$

- **Baseline.** A 3-room apartment of an urban-renewal building in the reference neighborhood
  (household size 3.18, median age 31) with no daycares, no school and no hidden effects expects
  $e^{-0.81} \approx 0.44$ children. Most neighborhoods have daycares and a school, so this is not
  a typical apartment.
- **Rooms.** At household size 3.18, 4, 5 and 6 rooms multiply a 3-room apartment's count by
  $e^{0.43} \approx 1.54$, $e^{0.76} \approx 2.14$ and $e^{0.89} \approx 2.44$. The step to 6 rooms
  is small: the largest apartments are also bought for comfort.
- **Household size** is the strongest term. With the coefficient 1.0 on $L_j$ and the other terms
  fixed, the expected count of a 4-room apartment is exactly proportional to $H_j - 1.7$: a
  household size of 4.66 doubles the reference neighborhood's count, and one of 2.44 halves it.
- **Crowding.** The product term is a fraction of the household term, so the two combine into one
  power of the household excess, $\big((H_j - 1.7)/1.48\big)^{\,1 - 0.15\,c_i}$: a power of 1.15
  at 3 rooms, 1.0 at 4, 0.85 at 5 and 0.70 at 6. Large apartments follow household size less
  steeply than small ones, in both directions. Where households are small, every apartment
  expects fewer children than at the reference, the small ones most: at household size 2.2, 0.29
  times at 3 rooms and 0.47 times at 6. The product term is positive there ($+0.33$ at 6 rooms),
  but it offsets only 30% of the household term's $-1.09$. Where households are large, every
  apartment expects more, the small ones most. The 6-to-3-room ratio is 2.44 at the reference,
  about 4.0 at household size 2.2 (families with children concentrate in the large apartments) and
  about 1.8 at 4.5 (crowded families fill the small ones too).
- **Small terms.** Daycares mark an area that suits families beyond what its household size
  says: many of them multiply the count by at most $e^{0.12} \approx 1.13$. Families settle near
  schools: an existing one multiplies it by $e^{0.10} \approx 1.11$ and a planned one by
  $e^{0.04} \approx 1.04$ (against none). At a fixed household size, an older neighborhood has
  more all-adult households, such as parents with grown children: ten more years of median age
  multiply it by $e^{-0.06} \approx 0.94$.
- **Project type.** A new area draws young families, while an urban-renewal building returns part
  of its apartments to their older owners: a new-area building multiplies the count by
  $e^{0.20} \approx 1.22$, so at the same features renewal holds 18% fewer children.

The dispersion $\phi = 3$ makes apartments with the same expected count differ more than a Poisson
draw: somewhat more of them hold no children, and a few hold a large family. No apartment holds
more than 10 children, about the limit for one family within a 16-year age span.

There is **no direct SES term**: SES acts mainly through the household size, which carries its
reverse-J (section 2.1), and also through the other neighborhood values and the room mix. There
is **no building-size term**: at a given neighborhood and project type, size acts only through the
room mix.

**The cohort split.** The apartment's children are split over kindergarten (kg, ages 3 to 6),
elementary (el, 7 to 12) and high school (hs, 13 to 18). A second hidden effect per building,
independent of $u_b$, stands for a building filling with one generation of families, since its
apartments are often sold within a few years:

$$
v_b \sim \mathcal N(\mu=0,\ \sigma^2=0.15^2)
$$

The **life-cycle score** $\theta_i$ is higher for older children:

$$
\theta_i = 0.20\,c_i - 0.20\,\mathrm{sat}(D_j) + 0.25\,\tilde M_j + 0.05\,\tilde H_j
- 0.25\,\mathbb 1\lbrace Z_j = \text{planned}\rbrace
- 0.30\,\mathbb 1\lbrace Y_b = \text{new area}\rbrace + v_b
$$

The score is zero for a 4-room apartment of an urban-renewal building in the reference
neighborhood (median age 31, household size 3.18) with no daycares, no planned school and
$v_b = 0$. One standard deviation of $v_b$ shifts the score by 0.15, three quarters of one more
room. Families move to larger homes as their children grow, daycares draw families with young
children, and an older neighborhood is further along the family cycle. A planned school marks a
new neighborhood that is still filling with young families, and a new-area building draws young
families too. The direct household-size term leans slightly older
(a household grows as its children are born), yet neighborhoods of large households hold younger
children overall, because they are younger (section 2.1) and have smaller apartments (section
2.2).

$$
p_{i,\mathrm{kg}} \propto 0.186\,e^{-1.0\,\theta_i},
\qquad
p_{i,\mathrm{el}} \propto 0.371,
\qquad
p_{i,\mathrm{hs}} \propto 0.443\,e^{1.1\,\theta_i}
$$

At $\theta_i = 0$ the probabilities are exactly 18.6%, 37.1% and 44.3%. Elementary, the middle
cohort, is the pivot: its weight does not depend on the score, so its probability moves less than
the other two, and a higher score moves children from kindergarten toward high school. A planned
school, for example, multiplies the odds of high school against kindergarten by
$e^{-(1.0 + 1.1) \cdot 0.25} \approx 0.59$, and a new-area building multiplies them by 0.53. Most
neighborhoods have daycares, about a fifth have a planned school and about a third of the
buildings are in a new area, so the average score is negative, and of all the children about 27%,
38% and 35% fall in the three cohorts. The reference
probabilities are set to give this split. Kindergarten is the smallest cohort mainly because it
spans 4 years of age, against 6 for each of the others.

A multinomial draw gives each child a cohort, with
$\mathbf p_i = (p_{i,\mathrm{kg}},\ p_{i,\mathrm{el}},\ p_{i,\mathrm{hs}})$:

$$
(N_{i,\mathrm{kg}},\ N_{i,\mathrm{el}},\ N_{i,\mathrm{hs}}) \sim \mathrm{Multinomial}(N_i,\ \mathbf p_i)
$$

The score has no SES term (SES acts through the other
values), no existing-school term (an existing school draws families but does not set their ages)
and no building-size term (the project type carries the young new areas and the older renewal
buildings; at a given neighborhood and project type, size acts only through the room mix).

### 2.4 Buildings: the sums we predict

The targets are the sums over each building's apartments:

$$
C_{b,k} = \sum_{i \in b} N_{i,k},
\qquad
k \in \lbrace \mathrm{kg}, \mathrm{el}, \mathrm{hs} \rbrace
$$

Each apartment expects $g(\mu_i) = \mathbb E[\min(N^{*}_i, 10)]$ children: the cap at 10 puts this
slightly below $\mu_i$. Each of its children is in cohort $k$ with the probability
$p_{i,k} = p_k(\theta_i)$ of section 2.3, whatever their number. So given the building's features
$x_b$ (its neighborhood's five values, its project type and its room counts) and the hidden
effects:

$$
\mathbb E\big[C_{b,k} \mid x_b, u_b, w_j, v_b\big] = \sum_{i \in b} g(\mu_i)\, p_k(\theta_i)
$$

Inside a building, $\mu_i$ and $\theta_i$ depend only on the rooms, so the $A_{br}$ apartments with
$r$ rooms share them: $\mu_i = e^{\bar\eta_{br} + u_b + w_j}$ and $\theta_i = \bar\theta_{br} + v_b$,
where $\bar\eta_{br}$ and $\bar\theta_{br}$ are the log mean and the score of an $r$-room apartment
in building $b$ without the hidden effects. With the room shares $s_{br} = A_{br}/A_b$, the sum
groups by room count:

$$
\mathbb E\big[C_{b,k} \mid x_b, u_b, w_j, v_b\big]
= A_b \sum_{r=3}^{6} s_{br}\, g\big(e^{\bar\eta_{br} + u_b + w_j}\big)\, p_k\big(\bar\theta_{br} + v_b\big)
$$

This form uses only the room counts, which are observed. At fixed room shares, neighborhood and
project type, it is **proportional to the number of apartments** $A_b$.

Given the features alone, the effects average out. They are independent of the features and of
each other, so $\mathbb E[e^{u_b + w_j}] = e^{(0.18^2 + 0.14^2)/2} \approx 1.026$. The cap rarely
binds ($g(\mu) \approx \mu$), and for the total the probabilities sum to 1:

$$
\mathbb E\Big[\sum_k C_{b,k} \;\Big|\; x_b\Big]
\approx 1.026\, A_b \sum_{r=3}^{6} s_{br}\, e^{\bar\eta_{br}}
$$

The exact sum holds $\mathbb E_{u,w}\big[g(e^{\bar\eta_{br} + u + w})\big]$ in place of
$1.026\, e^{\bar\eta_{br}}$. Over the dataset's buildings the approximation is 0.05% above it, and
at most 0.40% for one building.

Even a model that knew the hidden effects would not predict the counts without error, because each
apartment's count and split are random draws; without the effects, the error is larger. The
features explain about 83% of the variance of a building's total.

### 2.5 The dataset's columns

One row per building, the columns in this order:

| Column | Level | Symbol | Description |
|---|---|---|---|
| `building_id` | building | $b$ | the building's id, not a feature |
| `neighborhood_id` | neighborhood | $j$ | the neighborhood's id, not a feature; the bootstrap resamples by it (section 5) |
| `ses` | neighborhood | $S_j$ | socioeconomic status, standardized |
| `avg_household_size` | neighborhood | $H_j$ | average household size (people) |
| `median_age` | neighborhood | $M_j$ | median age (years) |
| `n_daycares_500m` | neighborhood | $D_j$ | daycares within 500 m |
| `school_status` | neighborhood | $Z_j$ | existing, planned or none |
| `project_type` | building | $Y_b$ | urban renewal or new area |
| `3_rooms` | building | $A_{b3}$ | apartments with 3 rooms |
| `4_rooms` | building | $A_{b4}$ | apartments with 4 rooms |
| `5_rooms` | building | $A_{b5}$ | apartments with 5 rooms |
| `6_rooms` | building | $A_{b6}$ | apartments with 6 rooms |
| `n_apartments` | building | $A_b$ | apartments, the sum of the four room columns |
| `n_kindergarten` | target | $C_{b,\mathrm{kg}}$ | kindergarten children |
| `n_elementary` | target | $C_{b,\mathrm{el}}$ | elementary children |
| `n_highschool` | target | $C_{b,\mathrm{hs}}$ | high-school children |

## 3. Preprocessing

The dataset's columns (section 2.5) become each model's design matrix in two steps: the shares and
the exposure, which learn nothing and run on the whole table before the split (section 3.1), and
the transformations of each feature (section 3.2).

### 3.1 Room shares and the exposure

The four room counts are replaced by three shares, `4_rooms_share`, `5_rooms_share` and
`6_rooms_share`:

$$
s_{br} = \frac{A_{br}}{A_{b3} + A_{b4} + A_{b5} + A_{b6}} = \frac{A_{br}}{A_b},
\qquad
r \in \lbrace 4, 5, 6 \rbrace
$$

The counts would repeat the building's size, which the exposure carries; the shares keep only the
mix. The 3-room share is dropped, since it equals $1 - s_{b4} - s_{b5} - s_{b6}$, so 3 rooms is
the reference. It is the smallest size, so each share reads as larger apartments in place of the
smallest, as 2.3's room terms do. A reference must also be present almost everywhere, which rules
out only 6 rooms (missing in 20% of all buildings, against under 1% for each other size).

The **exposure** is the number of apartments, $A_b$. The count models use it when the exposure is
switched on (section 4.1); the cohort-probability models never do.

### 3.2 Feature transformations

The trees (LightGBM) take the features as they are, with school status and project type one-hot,
every level kept (three and two indicators): a tree needs no reference level. The linear models drop
one reference level of each. They are penalized, so their base numeric columns are scaled to about
one standard deviation, and the penalty shrinks their effects alike. In
$z(x) = (x - \bar x) / \hat\sigma_x$, and wherever a bar or hat is over a feature, it marks a mean
or standard deviation learned on the rows a model is fitted on (local); the constants are fixed
(global). Candidates are optional: tuning gives a model its base columns alone or with one
candidate, and not every candidate is offered to every model (section 5).

#### SES

- $z(S_j)$: standard scaling, local mean −0.06 and SD 0.82 on the training part.
- Candidate, beside it: $(S_j - 0)^2$, the squared deviation from the global mean 0 (the
  national average), large at both ends of the SES scale. With $z(S_j)$ it lets the SES effect
  bend, as household size itself bends with SES (the reverse-J of section 2.1). The simulator itself has no direct
  SES term (section 2.3).

#### Household size

- $z(H_j)$: standard scaling, local mean 3.16 and SD 0.60 persons on the training part.
- Candidate, in its place: $z\big(\log(H_j - 1)\big)$. Children are the household members beyond
  the adults, so their number grows roughly in proportion to $H_j$ minus the adults, not by the
  same factor per person that $z(H_j)$ implies. Under the log link the expected count is then a
  power of the excess, $(H_j - 1)^{\beta}$ with $\beta$ learned, the form of section 2.3's household
  term. The 1 is the one adult every household has, not the simulator's 1.7: $H_j \ge 1.8$, so
  $H_j - 1.7$ comes close to 0, and its log would be dominated by the smallest households.

#### Median age

$z(M_j)$: standard scaling, local mean 30.7 and SD 5.6 years on the training part.

#### Daycares

- $D_j / 2 \approx (D_j - 0) / \hat\sigma_D$, with $\hat\sigma_D = 1.92$: scaling that keeps 0
  meaning no daycares.
- Candidate, in its place: $\log(1 + D_j) - \log(1 + \bar D)$, for diminishing returns: the
  first daycare counts more than the eighth. It is 0 at the local mean ($\bar D = 2.98$), not at no
  daycares. The simulator's $\mathrm{sat}(D_j)$ (section 2.3) also saturates, with a different curve.

#### School status

One-hot encoding with none as the reference: $\mathbb 1\lbrace Z_j = \text{existing}\rbrace$ and
$\mathbb 1\lbrace Z_j = \text{planned}\rbrace$, left as 0 or 1.

#### Project type

One-hot encoding with urban renewal as the reference:
$\mathbb 1\lbrace Y_b = \text{new area}\rbrace$, left as 0 or 1. The simulator gives it a
direct effect on both the count and the cohort split (section 2.3).

#### Room shares

$\tilde s_{br} = (s_{br} - \bar s_r) / 0.10$: centered with the local mean and scaled by one
common unit of 10 percentage points, so each coefficient reads as 10 points of the apartments
moved from 3 rooms to $r$ rooms. The 6-room share varies least (SD 0.43 after scaling), so it is
shrunk harder.

#### Number of apartments

`n_apartments` is a feature for the trees only, as it is. With the exposure, the prediction is $A_b$
times a rate per apartment, and the feature lets that rate depend on the size, for example fewer
children per apartment in large buildings; at fixed room shares, neighborhood values and project
type the simulator has no such dependence (section 2.4). Without the exposure, it is the trees' only
size information. The tree classifier of the cohort probabilities receives it too, though the
simulator's split has no size term (section 2.3). The linear models leave it out: size reaches them
only through the exposure, and without it they predict a building's count without knowing its size.

#### Interactions

Each interaction is a candidate: the three scaled shares times one neighborhood value (three
columns), so that the room mix's effect can change with that value. In the linear models only the
shares and the project type differ between the buildings of a neighborhood, so only a product with
one of them adds building-level variation; the project type gets none, since its effect in the
simulator is direct (section 2.3).

- **Shares × household size**, $\tilde s_{br}\, z(H_j)$: does the room mix matter less where
  households are large? In the simulator it does, since the small apartments fill up too (the
  crowding term of section 2.3).
- **Shares × SES**, $\tilde s_{br}\, z(S_j)$: more space can mean more children or more room per
  person.
- **Shares × median age**, $\tilde s_{br}\, z(M_j)$: the life cycle. The ages a large apartment
  holds may differ between old and young neighborhoods.
- **Shares × daycares**, $\tilde s_{br}\, D_j / 2$: daycares mark young children, so this targets
  the kindergarten share of the children. $D_j / 2$ enters uncentered, so each share's own
  coefficient reads at no daycares (7% of the buildings).

The first two ask how many children there are, the last two how old they are; each of the two
pairs is also one candidate (six columns). Only shares × household size has a counterpart in the
simulator.

## 4. Models

Two models predict a building's three cohort counts. **Independent cohorts** (Model 1) fits one
count model per cohort. **Total times probability** (Model 2) fits one count model for the
building's total and splits it by predicted cohort probabilities. A third model is planned (section
4.4). Every count model can take the number of apartments $A_b$ as its exposure (section 4.1): the
expected count is proportional to $A_b$ (section 2.4), and section 6.1 shows what leaving the
exposure out costs. Below, $x_b$ is section 2.4's features after section 3.2's transformations, and
$C_b$ is the count a model fits: a cohort's $C_{b,k}$ or the total $\sum_k C_{b,k}$.

### 4.1 The shared exposure treatment

A count model's mean $\mu_b$ of $C_b$ comes from a raw score $F(x_b)$: $\beta_0 + x_b^\top\beta$ in a
linear model, the sum of the trees in LightGBM. With the exposure, $f$ is the children per
apartment:

$$
\mu_b = A_b\, f(x_b) \ \ \text{with the exposure},
\qquad
\mu_b = f(x_b) \ \ \text{without},
\qquad
f = e^{F} \text{ (log link) or } f = F \text{ (identity link)}
$$

**Poisson loss, log link** (LightGBM Poisson, the Poisson GLM). The exposure is a log offset,
$\log\mu_b = \log A_b + F(x_b)$, fitted as the rate $C_b / A_b$ with weight $A_b$. With
$F_b = F(x_b)$, the two negative log-likelihoods differ only by a term free of $F$:

$$
\underbrace{\sum_b A_b\Big[e^{F_b} - \frac{C_b}{A_b}\,F_b\Big]}_{\text{rate, weight } A_b}
= \sum_b \big[A_b e^{F_b} - C_b F_b\big]
= \underbrace{\sum_b \big[\mu_b - C_b \log\mu_b\big]}_{\text{offset}} + \sum_b C_b \log A_b
$$

So the minimizer is the same. Each building's gradient and Hessian are the same in both forms, and
boosting starts both from the same constant, $F = \log\big(\sum_b C_b / \sum_b A_b\big)$, so
LightGBM grows the same trees. The Poisson GLM divides by the sum of the weights and adds an L2
penalty, the intercept unpenalized:

$$
\frac{1}{\sum_b A_b} \sum_b \big[A_b e^{F_b} - C_b F_b\big] + \frac{\alpha}{2}\lVert\beta\rVert^2
$$

With $\bar A = \sum_b A_b / n$ over the $n$ fitted buildings (about 40 on the training part), this
is $1/\bar A$ times the per-building mean
$\frac1n \sum_b \big[\mu_b - C_b \log\mu_b\big] + \frac{\alpha \bar A}{2}\lVert\beta\rVert^2$, up to
a constant. Without the exposure the mean is over buildings,
$\frac1n \sum_b \big[e^{F_b} - C_b F_b\big] + \frac{\alpha}{2}\lVert\beta\rVert^2$, so the same
$\alpha$ penalizes $\bar A$ times harder with the exposure.

**Squared error, identity link** (LightGBM Gaussian). A log offset added to an identity link would
give $f_b + \log A_b$, not a mean proportional to $A_b$. The weighted rate gives one:

$$
\frac12 \sum_b A_b \Big(\frac{C_b}{A_b} - f_b\Big)^2 = \frac12 \sum_b \frac{(C_b - A_b f_b)^2}{A_b}
$$

Divided by $\sigma_0^2$, this is the negative log-likelihood of
$C_b \sim \mathcal N(\mu = A_b f_b,\ \sigma^2 = \sigma_0^2 A_b)$ up to terms free of $f$, for any
$\sigma_0$: the variance grows with size, as that of a sum of $A_b$ apartments does. Each building's
Hessian is $A_b$ here (1 without the exposure; proportional to $\mu_b$ under the Poisson loss
either way), so LightGBM's L2 penalty and minimum split gain are weighed against a leaf's
apartments with the exposure and against its buildings without. The identity link can predict a
count of 0 or below, where the Poisson deviance (section 5) is undefined, so every prediction is
floored at the double-precision machine epsilon: $\hat\mu_b \leftarrow \max(\hat\mu_b,\ 2.2
\times 10^{-16})$. Only the identity link reaches the floor.

**NB2** (linear) takes $A_b$ directly, as the log offset, and minimizes the per-building mean of its
negative log-likelihood $\ell_{\mathrm{NB2}}$ with an L1 penalty, the intercept unpenalized:

$$
\log\mu_b = \log A_b + \beta_0 + x_b^\top\beta,
\qquad
\mathrm{Var}(C_b) = \mu_b\,(1 + \delta\,\mu_b),
\qquad
-\frac1n \sum_b \ell_{\mathrm{NB2}}(C_b;\ \mu_b, \delta) + \alpha \sum_j \lvert\beta_j\rvert
$$

The rate is not used: the $\delta\mu_b^2$ term grows with $A_b^2$, so NB2's likelihood of
$C_b / A_b$, weighted by $A_b$, is a different model. The overdispersion $\delta$ is fixed in each
fit and tuned with $\alpha$, since a penalized fit with $\delta$ free did not reach its optimum. The
variance has the form of section 2.3's apartment NB2 with $\delta$ in place of $1/\phi$, but
$\delta$ is not $1/3$: summed over $A_b$ apartments, their own term is only about
$\mu_b^2 / (3 A_b)$, and the $\mu_b^2$ term comes mainly from the hidden effects
($e^{0.18^2 + 0.14^2} - 1 \approx 0.05$ for the total).

### 4.2 Model 1: independent cohorts

$$
\hat C_{b,k} = A_b\, \hat f_k\big(x^{(k)}_b\big)
\ \ \text{(or } \hat f_k\big(x^{(k)}_b\big) \text{ without the exposure)}
$$

The direct approach: one count model per cohort, each fitted alone on its own count $C_{b,k}$ with
section 4.1's exposure treatment. The three cohorts use the same family, exposure setting and
hyperparameters (section 5); each has its own feature set $x^{(k)}_b$ (section 3.2). The four
families:

| Family | $f_k$ | Loss | Variance of $C_{b,k}$ | Penalty |
|---|---|---|---|---|
| LightGBM, Poisson | $e^{F}$, $F$ a sum of trees | Poisson | $\mu_b$ | L1 and L2 on the leaf values, a minimum split gain; tree size, learning rate and subsampling (section 5) |
| LightGBM, Gaussian | $F$, a sum of trees | squared error | $\sigma_0^2 A_b$ (constant without the exposure) | as above |
| Poisson GLM | $e^{\beta_0 + x^\top\beta}$ | Poisson | $\mu_b$ | L2 |
| NB2 | $e^{\beta_0 + x^\top\beta}$ | NB2 | $\mu_b(1 + \delta\mu_b)$ | L1 |

- **Trees and linear models.** The linear models get bends and interactions only through section
  3.2's candidates; the trees find their own.
- **The trade-off.** Each cohort gets its own rate function and features, and no split has to be
  modeled. In return nothing links the cohorts: each model sees only its own count, smaller and
  noisier than the total, and a building's total is only the sum of three separate predictions.
  Section 2.3 generates the children the other way, a total and then a split, which total times
  probability (section 4.3) follows.

### 4.3 Model 2: total × probability

### 4.4 Model 3: Dirichlet-multinomial (placeholder)

## 5. Tuning and evaluation protocol

## 6. Results and model inspection

Every number names the part it comes from. **Validation:** the models are fitted on the 913
training buildings and scored on the 305 validation buildings; every choice was made there.
**Test:** the two best runs are refitted on the 1,218 training and validation buildings and scored
once on the 305 test buildings, after every choice. Intervals are 95% intervals over 1,000
resamples of neighborhoods. The results are per cohort first. The composite pools the three
cohorts' cells and is the metric the runs were tuned and chosen on; the total is the cohorts' sum
per building. The bias is the mean of predicted minus true; section 5 defines the other metrics.
Pairs of values read independent cohorts / total times probability.

### 6.1 The 24 runs and the two best (validation)

Composite RMSE of each of the 24 tuned runs on validation:

| Model | Count model | Classifier | With the exposure | Without |
|---|---|---|---|---|
| independent cohorts | LightGBM, Poisson | — | **4.989** | 5.117 |
|  | LightGBM, Gaussian | — | 5.010 | 5.370 |
|  | Poisson GLM | — | 5.107 | 7.451 |
|  | NB2 | — | 5.087 | 7.484 |
| total times probability | LightGBM, Poisson | logistic | **4.913** | 4.961 |
|  | LightGBM, Poisson | LightGBM | 4.971 | 5.081 |
|  | LightGBM, Gaussian | logistic | 4.970 | 5.141 |
|  | LightGBM, Gaussian | LightGBM | 5.017 | 5.196 |
|  | Poisson GLM | logistic | 4.926 | 7.468 |
|  | Poisson GLM | LightGBM | 4.965 | 7.481 |
|  | NB2 | logistic | 4.938 | 7.430 |
|  | NB2 | LightGBM | 4.972 | 7.506 |

With the exposure every run lies within 4.91–5.11. Without it, the trees, which still take
`n_apartments` as a feature, lose 0.05–0.36; the GLMs and NB2, which then have no size information,
score 7.43–7.51.

Both best runs are LightGBM with a Poisson objective and the exposure:

| Tuned value | independent cohorts (one set for the three cohorts) | total times probability (the total's model) |
|---|---|---|
| leaves per tree | 4 | 4 |
| minimum buildings per leaf | 8 | 5 |
| learning rate | 0.055 | 0.097 |
| trees | 172 | 112 |
| L1 penalty | 0.000012 | 3.4 |
| L2 penalty | 2.2 | 0.00043 |
| minimum split gain | 0.93 | 0.19 |
| row subsample | 0.90 | 0.73 |
| column subsample | 0.77 | 0.96 |
| features | the base set; elementary adds SES² | the base set with SES² |

The cohort probabilities of total times probability come from a logistic regression (inverse
penalty 0.0041, sigmoid calibration) on the base set with the shares × daycares candidate
(section 3.2). Four leaves per tree, in both runs, and total times probability's five buildings per
leaf are the lower bounds of their ranges.

### 6.2 Scores and bias

| Part | Cohort | RMSE [95% interval] | MAE | wMAPE | Bias |
|---|---|---|---|---|---|
| Validation | kindergarten | 4.77 [4.02, 5.47] / 4.58 [3.86, 5.23] | 3.18 / 3.08 | 0.358 / 0.347 | −0.30 / −0.23 |
|  | elementary | 4.89 [4.20, 5.55] / 4.84 [4.19, 5.44] | 3.50 / 3.47 | 0.285 / 0.283 | +0.26 / +0.31 |
|  | high school | 5.29 [4.44, 6.19] / 5.30 [4.39, 6.28] | 3.70 / 3.66 | 0.329 / 0.325 | +0.43 / +0.36 |
|  | composite | 4.99 [4.38, 5.61] / 4.91 [4.33, 5.50] | 3.46 / 3.41 | 0.320 / 0.315 | +0.13 / +0.15 |
|  | total | 10.70 [9.21, 12.09] / 10.62 [9.17, 12.00] | 7.65 / 7.62 | 0.236 / 0.235 | +0.39 / +0.44 |
| Test | kindergarten | 5.75 [4.67, 6.84] / 5.70 [4.68, 6.73] | 3.81 / 3.76 | 0.350 / 0.345 | −1.11 / −1.04 |
|  | elementary | 6.34 [5.01, 7.75] / 6.40 [4.94, 7.90] | 4.02 / 3.96 | 0.289 / 0.284 | −0.52 / −0.55 |
|  | high school | 5.12 [4.23, 6.14] / 5.04 [4.20, 6.00] | 3.58 / 3.57 | 0.294 / 0.292 | −0.23 / −0.41 |
|  | composite | 5.76 [4.80, 6.74] / 5.74 [4.74, 6.77] | 3.81 / 3.76 | 0.308 / 0.305 | −0.62 / −0.67 |
|  | total | 13.79 [10.78, 16.80] / 13.91 [10.76, 17.03] | 8.59 / 8.56 | 0.232 / 0.231 | −1.86 / −2.01 |

Kindergarten has the largest relative error (wMAPE) on both parts. The largest RMSE is high
school's on validation and elementary's on test. From validation to test the wMAPE moves by at most
0.012, except high school's, which falls by 0.035 / 0.033. For context, the test part's labels hold
more children: a mean per building of 10.9 kindergarten children against 8.9 on validation, 13.9
elementary against 12.3, 12.2 high school against 11.3, and a largest total of 240 against 133.

![Bias by cohort, validation and test](figures/bias.png)

On validation every bias interval holds 0. On test every bias is negative: the kindergarten
interval excludes 0 ([−1.82, −0.47] / [−1.79, −0.40]), the elementary and high-school intervals
hold 0, and the composite and total intervals exclude 0.

The paired difference, total times probability − independent cohorts (negative favours total times
probability), on the same resamples:

| Difference | Validation | Test |
|---|---|---|
| RMSE, kindergarten | −0.198 [−0.377, −0.016] | −0.046 [−0.228, 0.146] |
| RMSE, elementary | −0.054 [−0.248, 0.111] | 0.052 [−0.114, 0.243] |
| RMSE, high school | 0.009 [−0.215, 0.250] | −0.078 [−0.218, 0.087] |
| RMSE, composite | −0.077 [−0.184, 0.022] | −0.019 [−0.104, 0.068] |
| RMSE, total | −0.072 [−0.389, 0.254] | 0.123 [−0.181, 0.418] |
| log loss, kindergarten | −0.00206 [−0.00359, −0.00070] | −0.00056 [−0.00158, 0.00043] |
| log loss, elementary | −0.00027 [−0.00097, 0.00039] | −0.00099 [−0.00156, −0.00046] |
| log loss, high school | −0.00137 [−0.00285, −0.00003] | −0.00127 [−0.00227, −0.00028] |
| log loss, composite | −0.00251 [−0.00449, −0.00077] | −0.00180 [−0.00309, −0.00051] |

Of the RMSE rows, only kindergarten's on validation excludes 0. The log loss, which scores the split
into cohorts, is lower for total times probability in every row; its interval excludes 0 for high
school and the composite on both parts, for kindergarten on validation and for elementary on test.

### 6.3 By size, and the worst buildings

On validation, grouped by the true count, every cohort is over-predicted in the smallest quarter
and under-predicted in the largest (total: +4.6 / +4.5 and −5.2 / −5.0). The buildings are
therefore split into four equal quarters by their predicted count, per cohort and for the total.

![RMSE by quarter of the predicted count, per cohort and the total, validation and test](figures/size_groups.png)

| Cohort | Quarter by predicted count | Validation RMSE | Validation bias | Test RMSE | Test bias | Test wMAPE |
|---|---|---|---|---|---|---|
| kindergarten | 1 (smallest) | 2.3 / 2.1 | +0.4 / +0.2 | 2.2 / 2.3 | −0.5 / −0.5 | 0.50 / 0.53 |
|  | 2 | 2.7 / 2.9 | −0.1 / −0.2 | 3.0 / 2.8 | −0.8 / −0.7 | 0.37 / 0.35 |
|  | 3 | 3.9 / 3.8 | −0.3 / +0.2 | 5.0 / 5.0 | −1.1 / −1.3 | 0.37 / 0.36 |
|  | 4 (largest) | 7.9 / 7.6 | −1.1 / −1.0 | 9.7 / 9.6 | −2.1 / −1.7 | 0.31 / 0.31 |
| elementary | 1 (smallest) | 2.4 / 2.5 | +0.5 / +0.7 | 2.7 / 2.7 | +0.3 / +0.3 | 0.44 / 0.43 |
|  | 2 | 3.6 / 3.7 | +0.1 / 0.0 | 3.4 / 3.8 | −0.5 / −0.5 | 0.29 / 0.32 |
|  | 3 | 5.0 / 4.8 | −0.6 / −0.5 | 5.5 / 5.1 | 0.0 / 0.0 | 0.32 / 0.28 |
|  | 4 (largest) | 7.2 / 7.1 | +1.0 / +1.0 | 10.6 / 10.8 | −1.9 / −2.0 | 0.25 / 0.25 |
| high school | 1 (smallest) | 2.1 / 2.2 | +0.7 / +0.6 | 2.7 / 2.6 | 0.0 / −0.1 | 0.36 / 0.37 |
|  | 2 | 3.8 / 3.6 | +0.1 / +0.2 | 3.8 / 3.7 | −0.3 / −0.1 | 0.34 / 0.35 |
|  | 3 | 5.3 / 5.4 | −0.2 / −0.5 | 4.7 / 4.3 | +0.1 / −0.2 | 0.32 / 0.29 |
|  | 4 (largest) | 8.1 / 8.1 | +1.1 / +1.2 | 7.9 / 7.9 | −0.7 / −1.2 | 0.24 / 0.25 |
| total | 1 (smallest) | 4.5 / 4.5 | +1.7 / +1.8 | 4.7 / 4.8 | −0.3 / −0.3 | 0.26 / 0.26 |
|  | 2 | 7.8 / 7.9 | −0.5 / −0.5 | 7.3 / 8.1 | −1.1 / −1.8 | 0.24 / 0.25 |
|  | 3 | 11.5 / 11.1 | −1.7 / −1.7 | 11.7 / 11.4 | −1.7 / −0.7 | 0.24 / 0.25 |
|  | 4 (largest) | 15.6 / 15.7 | +2.0 / +2.1 | 23.4 / 23.6 | −4.4 / −5.2 | 0.22 / 0.21 |

In every cohort and the total, on both parts, the RMSE grows with the predicted count, and the
wMAPE is higher in the smallest quarter than in the largest. On test the largest quarter is
under-predicted in every cohort, and kindergarten in every quarter; on validation the largest
quarter's bias is negative for kindergarten and positive for elementary and high school. The test's
largest quarters rest on few buildings: of each quarter's 76, the three largest errors carry
36% / 33% of the squared error in kindergarten, 52% / 54% in elementary, 42% / 40% in high school
and 45% / 47% in the total. By feature (validation, equal-count bins), the RMSE is higher in the
top bin than in the bottom one for the number of apartments and household size, and lower for
median age, in every cohort; for the total it moves bin by bin, from 6.0 / 5.9 (14–24 apartments)
to 15.9 / 15.7 (44–160). The bias stays between about −1.5 and +1.8 in every bin.

The five largest errors of the total on test; each cell is the true count → the predicted count:

| Apartments | Kindergarten | Elementary | High school | Total |
|---|---|---|---|---|
| 160 | 51 → 38.1 / 35.6 | 96 → 61.5 / 57.1 | 93 → 54.6 / 56.4 | 240 → 154.2 / 149.1 |
| 81 | 63 → 34.0 / 35.8 | 79 → 35.7 / 35.6 | 31 → 21.1 / 20.3 | 173 → 90.8 / 91.7 |
| 88 | 50 → 33.0 / 29.8 | 76 → 39.3 / 39.1 | 46 → 32.0 / 31.4 | 172 → 104.3 / 100.2 |
| 134 | 69 → 33.8 / 34.8 | 75 → 51.4 / 51.3 | 43 → 46.3 / 48.0 | 187 → 131.5 / 134.1 |
| 39 | 40 → 25.6 / 25.4 | 42 → 26.5 / 28.2 | 38 → 20.4 / 18.9 | 120 → 72.5 / 72.5 |

They are the same five buildings, in the same order, in both models, with 100.4 apartments on
average against 41.9 over the test part. Every cohort is under-predicted in them, except high
school in the 134-apartment building. On validation the five worst are also the same in both
models, but in both directions (errors of the total −46.6 to +42.4), with 82.2 apartments on
average against 38.7.

### 6.4 Importance

![Permutation importance on test](figures/importance.png)

Permutation importance is the increase in the composite RMSE when one column is shuffled
(10 shuffles): on train and validation for the models fitted on train, on test for the refitted
ones.

| Column | Train | Validation | Test |
|---|---|---|---|
| `avg_household_size` | 3.45 / 4.06 | 3.01 / 3.91 | 3.31 / 3.99 |
| `median_age` | 0.82 / 0.71 | 0.39 / 0.39 | 0.74 / 0.67 |
| `project_type` | 0.74 / 0.75 | 0.62 / 0.63 | 0.63 / 0.64 |
| `school_status` | 0.31 / 0.31 | 0.24 / 0.28 | 0.34 / 0.29 |
| `5_rooms_share` | 0.16 / 0.20 | 0.14 / 0.24 | 0.02 / 0.05 |
| `n_apartments` | 0.034 / 0.026 | 0.003 / −0.004 | −0.017 / −0.054 |

SHAP per cohort on test, the mean absolute contribution to the cohort's count in children per
building:

| Column | Kindergarten | Elementary | High school |
|---|---|---|---|
| `avg_household_size` | 2.56 / 2.39 | 3.45 / 3.90 | 3.13 / 4.05 |
| `median_age` | 1.51 / 1.61 | 1.08 / 0.77 | 0.11 / 0.70 |
| `project_type` | 2.29 / 2.31 | 1.34 / 1.30 | 0.01 / 0.44 |
| `school_status` | 0.40 / 0.88 | 0.15 / 0.14 | 1.13 / 1.02 |
| `5_rooms_share` | 0.05 / 0.14 | 0.36 / 0.42 | 0.55 / 0.61 |
| `n_apartments` | 0.01 / 0.07 | 0.10 / 0.10 | 0.09 / 0.09 |

Household size is first in every part, model and cohort; by permutation it is at least four times
the next column. The second column depends on the cohort: the project type for kindergarten and
elementary, school status for high school. For high school, median age and the project type count
several times more in total times probability than in independent cohorts. The `5_rooms_share`
falls from fifth by permutation on train and validation to eighth / sixth on test. `n_apartments` is last by
permutation on test, where shuffling it lowers the RMSE slightly, and ninth or tenth on train and
validation; by SHAP it is ninth of ten, averaged over the cohorts (0.07 / 0.09 children).
Section 7.3 discusses why.

### 6.5 One building's prediction

![SHAP waterfall of one test building's total, per apartment](figures/waterfall_typical.png)

**Why a waterfall's "mean prediction" differs per building.** A SHAP waterfall starts from a base,
the mean prediction over a set of background buildings, and adds one bar per column. Both best runs
multiply a rate per apartment by the building's `n_apartments`, and SHAP keeps the building's own
number of apartments while it averages over the background. Drawn in children, the base is
therefore the building's `n_apartments` × one background rate per cohort, and it differs per
building: on validation (100 explained buildings against 50 training buildings) the total's rate is
0.879 / 0.890 children per apartment, so the base runs from 12.3 children at 14 apartments to 102.9
at 117 (independent cohorts). The size, in its role as the exposure, sits in the base, not in a bar;
the `n_apartments` bar shows only how the rate per apartment changes with the size. Drawn per
apartment, as here, every building starts from the same rate: 0.930 for the refitted independent
cohorts on test, against 50 training and validation buildings. The figure explains the total, each
bar the sum of the three cohorts' bars. In it blue lowers the prediction and red raises it; in the
other figures blue is independent cohorts.

The building (test, independent cohorts) is the one whose absolute error of the total is closest to
the median over the test part (5.3 children), among the middle half of sizes (26–43 apartments). It
has 34 apartments, a predicted total of 21.3 children and a true total of 16 (total times
probability: 20.4). The error is almost all in elementary, 7.3 against 2; kindergarten (4.0 against
4) and high school (10.1 against 10) are close. Its household size, 2.77, lowers the rate the most
(−0.233 children per apartment).

## 7. Discussion

Section 6 reports; this section interprets. Every number is from section 6, from a check of the
split, or from the failure analysis on validation, and names its part. Only what an analyst of real data could see is used:
the features, the true counts and the predictions. What the simulator alone knows appears in two
paragraphs marked **possible only in simulation**. Pairs read independent cohorts / total times
probability.

### 7.1 Which model when

**By the error in children the two models are not told apart.** Of the paired RMSE differences
(section 6.2), only kindergarten's on validation excludes 0 (−0.198 [−0.377, −0.016]), and on test
it does not (−0.046 [−0.228, 0.146]). The elementary, high-school, composite and total intervals
hold 0 on both parts.

**They err on the same buildings.** On validation the two models' errors correlate 0.975 for
kindergarten, 0.983 for elementary, 0.979 for high school and 0.989 for the total, and the squared
difference between their predictions is 5.2%, 3.4%, 4.1% and 2.2% of the squared error. The five
worst buildings are the same in both models, on validation and on test (section 6.3). Both models
see the same features, so their agreement does not show that the error is unavoidable; section 7.2
asks that.

**Total times probability splits the children into cohorts better.** Its log loss is lower in
every row of section 6.2. The interval excludes 0 for high school on both parts (−0.00137 on
validation, −0.00127 on test), for kindergarten on validation, for elementary on test, and for the
composite on both (−0.00251 and −0.00180).

**The linear count models need the exposure.** It is their only information on the size
(section 3.2). On validation the 12 runs with the exposure lie within 4.91–5.11 (composite RMSE,
section 6.1). Without it the Poisson GLM and NB2 score 7.43–7.51, and the trees, which keep
`n_apartments` as a feature, lose 0.05–0.36. These gaps have no intervals; section 7.3 tests the
two roles of the size.

For the counts, either model serves. Total times probability is the choice where the split into
cohorts matters, and in no row of section 6.2 is it worse with an interval that excludes 0.

### 7.2 Why the models fail where they do

**More than counting noise.** A count varies around its expected value even when that value is
right: by a Poisson draw, the expected squared error equals the expected count. On validation, with the
predicted count as the expected one:

| Cohort | RMSE | RMSE of counting noise alone | Squared error, in multiples of counting noise [95% interval] |
|---|---|---|---|
| kindergarten | 4.77 / 4.58 | 2.93 / 2.94 | 2.7 [2.0, 3.4] / 2.4 [1.8, 3.1] |
| elementary | 4.89 / 4.84 | 3.54 / 3.55 | 1.9 [1.5, 2.4] / 1.9 [1.5, 2.3] |
| high school | 5.29 / 5.30 | 3.42 / 3.41 | 2.4 [1.8, 3.1] / 2.4 [1.7, 3.2] |
| total | 10.70 / 10.62 | 5.73 / 5.73 | 3.5 [2.7, 4.3] / 3.4 [2.7, 4.2] |

Every interval lies above 1: in each cohort the error holds more than counting noise.

**What the rest is, read from the errors (the total, validation).** The total's squared error was
fitted as a curve of the predicted count, with three parts: counting noise; extra noise between
households, which also grows in proportion to the count; and a part that grows with the count's
square, which the whole building shares. Their shares of the squared error are 29% [23, 37],
21% [0, 45] and 50% [24, 73] (total times probability: 29% [24, 37], 17% [−4, 39] and
54% [30, 76]). The household part's interval holds 0. The building's part is a spread of about
19% / 20% between a building's count and its prediction (interval 12–25% / 14–25%). It is either
factors the features do not hold or model error, and the errors cannot tell which. The unavoidable
RMSE of the total is therefore a range: 5.7 if only counting noise is unavoidable,
7.5 [5.6, 9.3] / 7.2 [5.2, 9.1] with the household noise, and up to the models' own 10.7 / 10.6 if
the building's part is all unseen factors.

Per cohort the curve was fitted with counting noise and the building's part only, so any
household noise falls into the building's part: a spread of 34% / 31% for kindergarten, 22% / 22%
for elementary and 29% / 29% for high school. Kindergarten's is the highest, and kindergarten has
the largest wMAPE on both parts (section 6.2), but the three intervals overlap. How much of the building's part is common to its neighborhood was
not measurable: estimated from 311 pairs of validation buildings that share a neighborhood, its
interval holds 0.

**Size.** In the fitted curve the counting noise grows with the square root of the count and the
building's part in proportion to it, so the error in children grows with the size while the
relative error falls. Section 6.3 shows both: in every cohort and on both parts the RMSE rises
with the predicted count, and the wMAPE is lower in the largest quarter than in the smallest.
Grouped by the true count on validation, small counts are over-predicted and large ones
under-predicted; this is regression to the mean, which any prediction with error shows. On validation no segment of a feature or of the
predicted total has more spread than the fitted curve expects. The test's largest quarters rest on
few buildings: three of each quarter's 76 carry 33–54% of its squared error.

**Validation against test.** The RMSE is higher on test for kindergarten (5.75 / 5.70 against
4.77 / 4.58) and elementary (6.34 / 6.40 against 4.89 / 4.84), and not for high school
(5.12 / 5.04 against 5.29 / 5.30), although the test part holds more children in every cohort
(section 6.2). The composite's intervals overlap ([4.80, 6.74] against [4.38, 5.61], independent
cohorts), and the composite wMAPE is not higher (0.308 / 0.305 against 0.320 / 0.315). Errors that
grow with the count fit kindergarten and elementary: the test part holds 6 of the 15 buildings
above 150 children, where validation holds none.

Two findings stay open:

- **The low end on validation.** The smallest quarter by predicted count is over-predicted in
  every cohort (+0.4 / +0.2, +0.5 / +0.7 and +0.7 / +0.6 children; the total +1.7 / +1.8;
  section 6.3). The total's standardised error there (true minus predicted, so negative is
  over-prediction), −0.35 [−0.55, −0.18] / −0.38 [−0.57, −0.22], excludes 0 over resampled
  neighborhoods of this part. The interval does not cover how the part itself was drawn, so the
  cause stays open: the models or the draw.
- **The under-prediction on test.** Every test bias is negative and kindergarten's interval
  excludes 0 ([−1.82, −0.47] / [−1.79, −0.40]), where every validation interval holds 0
  (section 6.2). Of 60 statistics of the three parts' labels, 5 fall outside the 95% band of
  random splits of the same sizes: four on validation, all low, and on test the kindergarten mean
  (10.9 against 9.3 on train and 8.9 on validation, the 99.6th percentile). Per
  apartment the test part holds 0.260 kindergarten children against 0.230 on train, 0.332
  elementary against 0.323 and 0.291 high-school against 0.290, the order of the three biases
  (−1.11 / −1.04, −0.52 / −0.55 and −0.23 / −0.41). One split and one look at the test part cannot
  tell the models from the draw.

**Possible only in simulation.** The simulator knows each building's expected counts given its
features alone, which is what a model of these features aims at. On the validation part their RMSE
is 4.57, 4.70 and 5.33 for the three cohorts, 4.879 for the composite and 10.552 for the total.
The models' composite RMSE is 2.3% / 0.7% above it and the total's 1.4% / 0.7%; for high school
both models are slightly below it (5.29 / 5.30): on one draw it is not a strict floor. Over
redraws of the counts the total's value is 11.62 [10.01, 13.74], so this validation draw is
quieter than average. Almost all of the building's part is therefore unseen factors, and the unavoidable
error sits near the top of the range above. The expected counts themselves over-predict this
validation part (the total by 1.27 children, against the models' 0.39 / 0.44): the part holds
fewer children than expected, which accounts for at least some of the low-end over-prediction.
About 37% of the building's part is common to the neighborhood, which the estimate from pairs
missed. The test part was not checked this way, so its under-prediction stays open.

### 7.3 Why `n_apartments` has low importance

`n_apartments` is last by permutation on test (−0.017 / −0.054) and ninth of ten by SHAP
(0.01 / 0.07 children for kindergarten, 0.10 / 0.10 for elementary and 0.09 / 0.09 for high
school; section 6.4), yet the predictions cannot do without the size. Both hold, because the size acts in two roles and the two methods measure one.

**What the methods hold fixed.** Both best runs predict a rate per apartment and multiply it by
the exposure, the building's number of apartments (section 3.1); `n_apartments` is also a feature
of the rate (section 3.2). Permutation shuffles the feature, and SHAP averages it over the
background; both leave the exposure at the building's own size. They measure only how the rate per
apartment changes with the size.

**Where the size is.** In SHAP it is in the base (section 6.5). On validation the base, the size
times one background rate, carries 42% / 40% of the differences between the buildings' predictions
for kindergarten, 59% / 60% for elementary, 61% / 58% for high school and 61% / 61% for the total;
the ten bars carry the rest. For the total, the base moves a building's prediction by 11.8 / 12.0
children on average, the largest bar (household size) by 7.8 / 8.9, and the `n_apartments` bar by
0.11 / 0.16.

**The two roles, tested.** The best runs were refitted on train, with their tuned values, with the
size in both roles, as the exposure only, as a feature only, and in neither. RMSE on validation:

| The size enters as | Kindergarten | Elementary | High school | Composite | Total |
|---|---|---|---|---|---|
| the exposure and a feature (the best runs) | 4.77 / 4.58 | 4.89 / 4.84 | 5.29 / 5.30 | 4.99 / 4.91 | 10.70 / 10.62 |
| the exposure only | 4.75 / 4.57 | 4.87 / 4.83 | 5.37 / 5.28 | 5.00 / 4.90 | 10.70 / 10.57 |
| a feature only | 5.23 / 4.61 | 4.96 / 4.82 | 5.37 / 5.28 | 5.19 / 4.91 | 10.84 / 10.61 |
| neither | 6.61 / 6.42 | 7.29 / 7.07 | 7.31 / 7.06 | 7.08 / 6.86 | 17.96 / 17.61 |

Without the size the RMSE rises in every cohort, with intervals that exclude 0: by 1.84 / 1.84
for kindergarten, 2.40 / 2.24 for elementary and 2.02 / 1.76 for high school (composite
+2.09 [1.50, 2.72] / +1.94 [1.40, 2.51]). Either role alone recovers most of it by RMSE: against
both roles, no RMSE difference of the exposure-only or the feature-only fit excludes 0, in any
cohort. Dropping the exposure does worsen the Poisson deviance (a feature only − both, composite:
+0.166 [0.074, 0.281] / +0.080 [0.008, 0.156]); per cohort that interval excludes 0 for elementary
and high school in independent cohorts only. Given the exposure, the feature adds
nothing measurable (the exposure only − both, composite RMSE: +0.014 [−0.016, 0.049] /
−0.013 [−0.040, 0.017]). In total times probability the exposure-only fit is slightly better by
MAE (composite −0.019 [−0.035, −0.001]). The gain is under 1%, from fits that were not tuned, on
the part that chose the tuned values, so the best runs were kept.

**Possible only in simulation.** At fixed room shares, neighborhood values and project type, the
simulator's expected count is proportional to the number of apartments (section 2.4). A rate that
does not change with the size is then the right answer, and a low importance of the `n_apartments`
feature is what a good model shows.

### 7.4 Future steps

Each step answers a finding above.

1. **Model 3, with building and neighborhood effects (section 4.4).** About half of the total's
   squared error on validation is shared by the whole building (50% [24, 73] / 54% [30, 76]), and
   the two models cannot say how much of it is unseen factors or how much belongs to the
   neighborhood (section 7.2). A model that estimates these effects estimates both and gives each
   prediction an interval.
2. **A split by neighborhood.** The split is random over buildings, so buildings of one
   neighborhood fall in train and in the scored parts: the scores are for new buildings in known
   neighborhoods, and the error in a new neighborhood was not measured. The random split also
   left validation, where every choice was made, without a very large building (largest total 133,
   against 198 on train and 240 on test). Larger errors on test were expected before the test
   look; the total's RMSE is 13.79 / 13.91 on test against 10.70 / 10.62, with the wMAPE unchanged
   (0.232 / 0.231 against 0.236 / 0.235). A split by neighborhood should also balance the sizes.
3. **Importance that moves the feature and the exposure together.** Today's ranking leaves out
   the 40–61% of the differences between predictions that sit in the SHAP base (section 7.3).
4. **`n_apartments` as the exposure only.** Untuned, it is within 0.02 of both roles by composite
   RMSE on validation, with intervals that hold 0, and in total times probability it is slightly
   better by MAE (section 7.3). Tuned, it would give a
   simpler model whose importance ranking has no second size column.
