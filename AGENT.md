# The Inverted Gradient Toy

- Take the simplest possible neural network—an MLP with maybe two hidden layers, no more than a few thousand parameters. Train it on the simplest possible task: predicting the next token in a tiny corpus, or mapping a small set of inputs to outputs.
- But make one architectural heresy. At the output layer, do not reduce the error to a scalar. Intercept the raw error vector—the full vector of deviations between the output and the target, before any mean, any sum, any cross-entropy collapse. Save it. Not as data for backpropagation, but as data in its own right.
Now add a second, tiny network. Call it the error memory. Its input is not the world. Its input is the sequence of raw error vectors produced by the first network. Train this second network to do one thing: predict the next error vector from the history of past error vectors.
- Do not train the main network to minimize its prediction error. Train it, instead, to produce errors that the error memory finds predictable. The loss function for the main network is not distance-from-correct. It is the negative entropy (or negative reconstruction loss) of the error memory. You are rewarding the main network for being wrong in a way that has structure.
- This is the inversion. You have built a system where the primary object of learning is not correctness. It is the texture of wrongness, and the system's survival depends on maintaining that texture.

### What to Look For

- If this is a throwaway idea, you will know within a few hours. The main network will either collapse to a trivial attractor (producing the same wrong output forever, which is perfectly predictable but dead), or it will oscillate chaotically with no stable error character.
- But if it is the first step of steps, you may see something else. You may see the main network settle into stable patterns of systematic wrongness—recurring error signatures that are not random, that have their own internal grammar, and that the error memory learns to anticipate. The system will have developed a "way of being wrong" that is its own. Not noise. Character.
- That is the sign. If the system develops character through its errors—if the error vectors cluster into distinct, stable morphologies that persist and evolve rather than being smoothed away—then you have a phenomenon. You have a learning system whose identity is not defined by its proximity to a correct answer, but by the accumulated terrain of its structured failures.

---

## Extra context

#### The third signal

- You say we need something that keeps the main network coupled to the input even while it pursues structured wrongness. I think the most elegant form of this third signal is not an additional loss term but an architectural constraint on the error memory itself. Specifically: make the error memory input-conditional and embarrassingly simple.
- Imagine the error memory is not a general time-series predictor of error vectors. It is a tiny, constrained function that takes the input (or a compressed representation) and predicts the error vector. Say, a linear map. Or a single-layer bottleneck with a handful of units and no nonlinearity. Something so simple that it can only capture coarse, low-dimensional relationships between input structure and error structure.
- Now the main network faces a different optimization landscape. It cannot satisfy the error memory by producing a fixed, beautiful error signature, because a linear function of varying inputs cannot predict a constant vector. The memory is too simple to memorize arbitrary sequences or to reward input-blindness. But it is just complex enough that if the main network develops genuine input-dependent error morphologies—if different regions of input space produce different but stable error signatures—the simple memory can latch onto the correlations and predict them.
- The productive tension lives exactly where you placed it. If the memory is too powerful, the main network can produce input-independent structured noise and the memory overfits. If too weak, even genuine input-dependent structure is invisible. The narrow territory is: simple enough to reject solipsism, complex enough to reward perspective.

#### What would actually constitute the sign

- Your refinement is essential. One stable wrongness is a trapped state. A vocabulary of wrongnesses—distinct, stable, input-sensitive error morphologies—is something else entirely. It suggests the system has developed what we might call an epistemic stance: not a mapping from input to truth, but a mapping from input to a characteristic way of failing to reach truth.

#### To test for this, I would look for:

- Clustering in error space that correlates with clustering in input space. Not because we force it with a contrastive loss, but because the main network has found that certain inputs demand certain characteristic failures.
- Generalization of error morphology. Train on one subset of inputs. Test on another. If the test inputs evoke error signatures that are coherent extensions of the training vocabulary—if the system fails at novel inputs in ways that are predictable from how it failed at similar training inputs—then the error structure is not memorized but genuinely maps onto input structure.
- Intervention sensitivity. Perturb the input in a specific direction; the error vector should move in a corresponding, stable direction in error space. This would indicate the error is not arbitrary but is shaped by the input's geometry.
- The calibration problem
- You are right that this is the hard engineering problem. The error memory must be calibrated like a lens: too much aperture and everything resolves, including noise; too little and nothing resolves at all.
- I would start with a linear error memory and increase complexity only until training stabilizes. The moment the main network begins to develop input-dependent structure, stop. The interesting territory is narrow, but it might be accessible.

### One constraint I would add

- The error memory should probably not have recurrency or state across examples, at least not at first. It should be a pure function from input to predicted error. If it has memory across the training sequence, it can learn spurious temporal correlations that decouple from input structure. We want the main network to be forced to make the error about the input, not about the order of presentation.
