These are notes on our discussion about the [AI2](https://www.sri.inf.ethz.ch/papers/sp2018.pdf) paper.

     AI2: Safety and Robustness Certification of Neural Networks with Abstract Interpretation
     Timon Gehr, Matthew Mirman, Dana Drachsler-Cohen, Petar Tsankov, Swarat Chaudhuri, Martin Vechev

### Background and motivation

The paper is *not* about learning per se. Instead, it is about analyzing neural networks that have already been learned. The goal is to be able to prove that a neural network is robust to *adversarial examples.*

Let ```i``` be an image, ```n``` be a neural network, and ```l = n(i)``` be the label attributed to ```i``` by ```n```. An adversarial example is an image ```i'``` created by performing small perturbations on ```i``` with the objective of "tricking" the neural network into mislabeling ```i'```. Robustness against adversarial attacks involves a notion of continuity: Small perturbations to the input image should not cause large perturbations to the resulting label. In other words:

**Problem statement.**&nbsp;&nbsp;&nbsp; Consider the tuple ```(n, i, l, P )``` where ```n``` is a feed-forward neural network, ```i``` is an image, ```l = n(i)``` the label given to ```i``` by ```n```, and ```P``` is a function from image to set of images where ```P(i)``` be the set of images obtained by making perturbations to ```i```.
Informally, the goal is to prove that, if ```n(i) = l```, then for all ```i' ∈ P(i)```, ```n(i') = l'``` where the "distance" between ```l``` and ```l'``` is small.

The paper actually generalizes the setting to ```(n, I, L, P )``` where ```I``` is a set of input images and ```L``` is a set of labels.

### Intermediate representation
The paper restricts itself to *feed-forward* neural networks. These are directed acyclic graphs. There are no feedback loops. The restriction to feed-forward neural networks is important. It allows us to map a neural network into a simple programming model called *conditional affine transformation* functions (CAT functions). This programming model has no loops and only bounded recursion.  Removing unbounded loops and recursion significantly simplify the analysis.

Section 2 of the paper explains how one can translate a feed-forward neural network into CAT functions. The analysis via abstract interpretation is then performed on the CAT functions representing the neural network.

### Analysis
To argue for robustness, we must not only consider how a network (more precisely, the CAT function representation of the network) classifies an image or a set of images. Instead, we must ask the question of how the network classifies images in the vicinity of the image or set of images.

Let's say a neural network is a function ```n : I → L``` from image to label. To argue about for robustness, we must argue not about a particular image, but about a set of images. We can rethink a neural network ```N : P(I) → P(L)``` as a function not from image to label but from a set of images ```P(I)``` to a set of labels ```P(L)```. The behavior of ```N``` is defined as:

```
N(S) = {n(s) | for all s ∈ S}
```

Up to this point, we have only swept the dust under the rug. To speak about the behavior of ```N```, we still need to evaluate ```n(s)``` for all ```s ∈ S```. When it comes to proving robustness against adversarial attacks, the size of ```S``` is prohibitively large.

Here is where abstract interpretation comes into play. We abstract a set of images ```S``` into a single mathematical object ```A``` and we analyze the behavior of the neural network on ```A```. But we need to think about what it means to operate on this abstract image. Since this abstract object is no longer an image or a set of images, we cannot apply ```n``` or ```N``` to it. Instead, we need to formulate a corresponding "abstract" neural network, say ```N'```, that operates on abstract images. This is discussed on sections 3 and 4 of the paper.