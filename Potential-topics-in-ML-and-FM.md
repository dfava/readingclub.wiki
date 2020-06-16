# Narrowing it down
From the list of topics in the [Overview](https://github.com/dfava/readingclub/wiki/Potential-topics-in-ML-and-FM/_edit#overview) and other discussions, we compiled the following sub-list that seems interesting to the participants of our first meeting.

#### Software Engineering / Programming languages / formal methods for ML/AI/statistics
- Verification of Neural Networks
  - Neural network safety and robustness via abstract interpretation ([AI2](http://ai2.ethz.ch/), [pdf](https://www.sri.inf.ethz.ch/papers/sp2018.pdf))
  - Efficient SMT solver for verifying neural networks ([Reluplex](https://github.com/guykatzz/ReluplexCav2017), [pdf](https://arxiv.org/pdf/1702.01135))
  - Safety Verification of Deep Neural Networks ([pdf](https://arxiv.org/pdf/1610.06940))
  - Concolic Testing for Deep Neural Networks ([pdf](https://arxiv.org/pdf/1805.00089))
- Programming ML
  - [TensorFlow](https://www.tensorflow.org/) ([pdf](https://arxiv.org/pdf/1603.04467))
  - Probabilistic programming languages
  - This is more on the HW side, but ARM has announced [project trillium](https://www.arm.com/news/2018/02/arm-project-trillium-offers-the-industrys-most-scalable-versatile-ml-compute-platform) 
- Interactive proof assistant and ML
  - [Certigrad](https://github.com/dselsam/certigrad) ([pdf](https://arxiv.org/pdf/1706.08605))
    - [Lean](https://github.com/leanprover/lean) theorem prover (dependent type theory [pdf](https://arxiv.org/pdf/1505.04324), system description [pdf](http://citeseerx.ist.psu.edu/viewdoc/download?doi=10.1.1.710.362&rep=rep1&type=pdf))

#### ML/AI/statistics towards programming / formal methods
- Deep learning and theorem proving ([web](https://research.google.com/pubs/pub45813.html), [pdf](https://arxiv.org/pdf/1701.06972))
- Invariant and specification learning ([pdf](http://old.automata.rwth-aachen.de/download/papers/loeding/CAV-GLMN14.pdf))
- Synthesis of programs
  - Syntax-guided synthesis ([pdf](https://cloudfront.escholarship.org/dist/prd/content/qt1g67m7hp/qt1g67m7hp.pdf))
- Random testing and ML

#### Other
- Interpretable machine learning
- PAC learning


# Resources
- Machine learning and formal methods at [Dagstuhl](https://www.dagstuhl.de/en/program/calendar/semhp/?semnr=17351)
- Workshop on learning in verification ([LiVe'18](https://www7.in.tum.de/~kretinsk/LiVe2018.html), [LiVe'17](https://www7.in.tum.de/~kretinsk/LiVe2017.htm))
- Summit on machine learning meets formal methods [FLoC'18](http://www.floc2018.org/summit-on-machine-learning/)
- Logic and learning school, [FOPSS](http://fopss18.mimuw.edu.pl/)

# Overview
Potential topics around the intersection of Machine Learning (ML), Formal Methods (FM), Programming Languages (PL) and Logic.

We separate them in two classes:
1. [ML and Statistics borrowing/benefiting from FM and PL](https://github.com/dfava/readingclub/wiki/Potential-topics-in-ML-and-FM/_edit#1-ml-and-statistics-borrowingbenefiting-from-fm-and-pl)
2. [PL and FM benefiting from ML](https://github.com/dfava/readingclub/wiki/Potential-topics-in-ML-and-FM/_edit#2-pl-and-fm-benefiting-from-ml)

## 1. ML and Statistics borrowing/benefiting from FM and PL

### 1.1 Proving properties of ML algorithms
- For example, proving safety of the new airborne collision system ACA.  ACA was built by training an ML algorithms using flight data.  This is very different from its predecessor, TCAS.
- People:
  - [Guy Katz](http://katz-lab.com/)
  - [Andre Platzer](http://symbolaris.com/) KeYmaera X (CMU)

### 1.2 Probabilistic programming
- Elevating probabilities and distributions to first class citizens.
- People:
  - [Joost-Pieter Katoen]() (RWTH Aachen, Germany)
  - [Dan Roy](http://danroy.org/) (Univ. of Toronto)
  
### 1.3 Proving properties of cyber-physical / hybrid systems
- There is a component of uncertainty that is captured by statistics and relates to machine learning
- People:
  - [Andre Platzer](http://symbolaris.com/) KeYmaera X (CMU)
  - [Marta Kwiatkowska](http://www.cs.ox.ac.uk/people/marta.kwiatkowska/), PRISM (Oxford)
  - [Kim Larsen](http://people.cs.aau.dk/~kgl/) LASSO (Learning, analysis, synthesis and optimization of cyber-physical systems) (Aalborg University, Denmark)
  - [Erika Ábrahám](https://ths.rwth-aachen.de/people/erika-abraham/) (RWTH Aachen, Germany)
 
## 2. PL and FM benefiting from ML

### 2.1 ML to improve FM/PL tools
- Use of ML algorithms to, for example, improve automated theorem proving (e.g. searching and applying tactics) and SAT solving
- ``Meta-usage of machine learning (e.g. to predict the best tools to be applied to a verification problem)'' [LiVe'2018](https://www7.in.tum.de/~kretinsk/LiVe2018.html)
- People:
  - [Jan Kretinsky](https://www7.in.tum.de/~kretinsk/)

### 2.2 Learning program invariants
- For example, arithmetic programs (Grobner basis)
- People:
  - [Alex Aiken](http://theory.stanford.edu/~aiken/) (Stanford)
  - [Michael Ernst](https://homes.cs.washington.edu/~mernst/), Daikon, (Univ. Washington)
  - [ThanhVu (Vũ) H. Nguyen](http://cse.unl.edu/~tnguyen/), DIG (Univ. of Nebraska-Lincoln)
  - [Ashish Tiwari](http://www.csl.sri.com/users/tiwari/) (SRI)

### 2.3 Learning programs (Synthesis)

#### 2.3.1 Learning programs from examples
- People:
  - [Sumit Gulwani](https://www.microsoft.com/en-us/research/people/sumitg/), Flash Fill (MS Research)

#### 2.3.2 Learning programs from "sketches"
- People:
  - [Armando Solar-Lezama](https://people.csail.mit.edu/asolar/) (MIT)

#### 2.3.3 Counter Example Guided Inductive Synthesis (CEGIS)
- People:
  - [Rajeev Alur](http://www.cis.upenn.edu/~alur/) (U. Penn)
  - [Sanjit Seshia](http://people.eecs.berkeley.edu/~sseshia/) (UC Berkeley)

#### 2.3.4 Synthesis and concurrent systems
- For example, placement of atomic blocks, or barriers, locks, etc.
- People:
  - [Martin Vechev](https://www.srl.inf.ethz.ch/vechev.php) (ETH)
  - [Pavol Černý](http://ecee.colorado.edu/pavol/) (Colorado Univ., Bolder)
  - [Thomas Henzinger](http://pub.ist.ac.at/~tah/) (IST, Austria)

#### 2.3.5 Learning programs from software repositories

#### 2.4 Learning memory models from litmus tests
- People:
  - [Emina Torlak](https://homes.cs.washington.edu/~emina/index.html) (Univ. Washington)