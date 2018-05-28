
## Introduction

We recently papers on the topic of verification of neural networks and we discussed informally the idea of **robustness** in neural networks, especially in relation to classification.

## Definition of robustness

In this notes, we try to make an effort to formalize the idea of robustness, by bringing together several observation proposed during the meeting.

At first, we may interpret **robustness** as the property guaranteeing that a neural network behaves in a consistent and stable way; however, _behaving in a consistent_ way may imply different properties:

* **Generalization**: the neural network correctly classifies previously unseen samples from the training domain (e.g.: a network trained on Internet pictures to discriminate between dogs and cats correctly classifies a newly-taken picture of my dog).

* **Domain adaptability**, **robustness to domain shift** or **covariate shift adaptation**: the neural network correctly classifies previously unseen samples from a closely-related domain different from the training domain (e.g.: a network trained to discriminate between dogs and cats correctly classifies picture of a dog of a breed not previously known).

* **Robustness to adversarial samples**: the neural network correctly classifies samples from the training domain that have been handcrafted to fool the network (e.g.: a network trained to discriminate between dogs and cats correctly classifies a picture of a dog to which an adversarial noise-like image was super-imposed to compromise the classification property). This seems to fit Gehr's paper.

* **Formal robustness**(?): the neural network provides guarantees on outputs  (e.g.: a network trained to control a airplane collision detection systems will not produce an output leading to a collision). This seems to fit Katz's paper.

In the case of _robustness to adversarial examples_, we notice that our definition excludes an idea of robustness in absolute terms; robustness is tied to the definition of a _domain_ and _adversarial transformations_.

### Adversarial transformation
Let ```n()``` be a neural network and ```x``` a sample with label ```l```; that is, ```n(x)=l```. An adversarial transformation is a function A that projects a sample ```x``` onto a new sample ```x'```, such that ```n(x')=l'```.

In general, we can always find a function A with the above property, and this is not very interesting (e.g.: A() may be the constant function mapping the picture of any cat to a picture of Snoopy). Two further properties make adversarial transformation interesting: (i) they minimize the amount of change of ```x``` (e.g.: very few pixel are changed); (ii) they produce a new sample ```x'``` that is misclassified by the neural network, but which is easily classified by the true classifier (e.g.: the adversarial example is still easily classified as a cat by a human observer but it gets identified as a dog by the neural network).

Notice that the last property induces a specific notion of adversarial transformation. In general, we do not want a neural network which is over-sensitive to all transformations, nor we want a neural network which is insensitive to all transformations. We want a network that is sensitive to meaningful transformations, and insensitive to adversarial transformations. This actually agrees with another definition of robustness that define a classifier robust if it can capture small changes along dimensions of interests, but remain unaffected by changes along irrelevant dimensions or noise. 

### Domain
Samples (e.g.: images of dogs) are drawn from a feature space (e.g.: the space of all possible images). The domain ```D``` is the specific sub-space of the feature space from which samples are drawn. Defining the boundaries of the domain is non-trivial. 
In general, we may state that samples come from the domain; however, given the high dimensionality of the domain, it is hard to characterize the domain from the samples.

A common assumption about domain is _natural clustering_ (Bengio2012): given a (proper) domain, samples naturally gather in high-density clusters, usually associated with different classes. Between high-density clusters we can always find a continuous path through low-density areas or outside the domain corresponding to meaningless samples (e.g.: if we have a cluster for dogs and a cluster for cats we may find a path between the two, from which we can samples images of nonexistent creatures half-way between cats and dogs). 

### Adversarial robustness
We can now state:
* Robustness can not be defined in absolute terms over a domain ```D```. A neural network implies a hard boundary in the sample space. We can always find a minimal adversarial transformation of samples along the boundary that will cause a flip of label.
* Robustness can not be defined in relation to an adversarial transformation ```A()```. As before, a neural network implies a hard boundary in the sample space. We can always find samples arbitrarily close to the boundary such that the application of the adversarial transformation will cause a flip of the label.

It follows that we need to define adversarial robustness both in terms of samples (or region of the domain ```D```) and adversarial transformation (```A()```). For instance, Gehr et al. define adversarial robustness with reference to the available samples and to a transformation affecting the brightness of the pixels. The construction of Boxes, Zonotopes and Polyhedra may the be seen as an attempt to capture the high-density region from which samples and adversarial samples are coming from. Maybe, it could be related to the definition of a uniform probability distribution over domain covered by Boxes, Zonotopes and Polyhedra. 
     