## Isoderivatives
### Gradient
$$
\nabla_x \phi_{(0,0)} = \frac{1}{2\Delta x(1+2\alpha)}\left[(\phi_{(+,0)}-\phi_{(-,0)})+\alpha(\phi_{(+,+)}-\phi_{(-,+)})+\alpha(\phi_{(+,-)}-\phi_{(-,-)})\right]
$$ 
For a grid of 5 by 5 the gradient in x direction of the point will be:
$$
\nabla_x \phi_{(1,1)} = \frac{1}{2\Delta x(1+2\alpha)}\left[(\phi_{(2,1)}-\phi_{(5,1)})+\alpha(\phi_{(2,2)}-\phi_{(5,5)})+\alpha(\phi_{(2,5)}-\phi_{(5,2)})\right]
$$ 
$$
\nabla_x \phi_{(2,1)} = \frac{1}{2\Delta x(1+2\alpha)}\left[(\phi_{(3,1)}-\phi_{(1,1)})+\alpha(\phi_{(3,2)}-\phi_{(1,5)})+\alpha(\phi_{(3,5)}-\phi_{(1,2)})\right]
$$ 
$$
\nabla_x \phi_{(3,1)} = \frac{1}{2\Delta x(1+2\alpha)}\left[(\phi_{(4,1)}-\phi_{(2,1)})+\alpha(\phi_{(4,2)}-\phi_{(2,5)})+\alpha(\phi_{(4,5)}-\phi_{(2,2)})\right]
$$ 
$$
\nabla_x \phi_{(4,1)} = \frac{1}{2\Delta x(1+2\alpha)}\left[(\phi_{(5,1)}-\phi_{(3,1)})+\alpha(\phi_{(5,2)}-\phi_{(3,5)})+\alpha(\phi_{(5,5)}-\phi_{(3,2)})\right]
$$ 
$$
\nabla_x \phi_{(5,1)} = \frac{1}{2\Delta x(1+2\alpha)}\left[(\phi_{(1,1)}-\phi_{(4,1)})+\alpha(\phi_{(1,2)}-\phi_{(4,5)})+\alpha(\phi_{(1,5)}-\phi_{(4,2)})\right]
$$ 

## Laplacian

$$
\nabla_x^2 \phi = \nabla_x\cdot (\nabla_x \phi) = \frac{1}{2\Delta x(1+2\alpha)}\left[(\nabla_x\phi_{(+,0)}-\nabla_x\phi_{(-,0)})+\alpha(\nabla_x\phi_{(+,+)}-\nabla_x\phi_{(-,+)})+\alpha(\nabla_x\phi_{(+,-)}-\nabla_x\phi_{(-,-)})\right]=
$$

$$
(\nabla_x\phi_{(+,0)}-\nabla_x\phi_{(-,0)})=\frac{1}{2\Delta x(1+2\alpha)}\left[(\phi_{(+2,0)}-\phi_{(0,0)})+\alpha(\phi_{(+2,+)}-\phi_{(0,+)})+\alpha(\phi_{(+2,-)}-\phi_{(0,-)})\right] - \left[(\phi_{(0,0)}-\phi_{(-2,0)})+\alpha(\phi_{(0,+)}-\phi_{(-2,+)})+\alpha(\phi_{(0,-)}-\phi_{(-2,-)})\right]
$$
$$
\alpha(\nabla_x\phi_{(+,+)}-\nabla_x\phi_{(-,+)})=\frac{\alpha}{2\Delta x(1+2\alpha)}(\left[(\phi_{(+2,+)}-\phi_{(0,+)})+\alpha(\phi_{(+2,+2)}-\phi_{(0,+2)})+\alpha(\phi_{(+2,0)}-\phi_{(0,0)})\right]- \left[(\phi_{(0,+)}-\phi_{(-2,+)})+\alpha(\phi_{(0,+2)}-\phi_{(-2,+2)})+\alpha(\phi_{(0,0)}-\phi_{(-2,0)})\right])
$$
$$
\alpha(\nabla_x\phi_{(+,-)}-\nabla_x\phi_{(-,-)})=\frac{\alpha}{2\Delta x(1+2\alpha)}(\left[(\phi_{(+2,-)}-\phi_{(0,-)})+\alpha(\phi_{(+2,0)}-\phi_{(0,0)})+\alpha(\phi_{(+2,-2)}-\phi_{(0,-2)})\right]- \left[(\phi_{(0,-)}-\phi_{(-2,-)})+\alpha(\phi_{(0,0)}-\phi_{(-2,0)})+\alpha(\phi_{(0,-2)}-\phi_{(-2,-2)})\right])
$$
$$
sum = (1+2\alpha^2)\cdot(\phi_{(+2,0)}+\phi_{(-2,0)}-2\phi_{(0,0)})+\alpha\left[2\phi_{(+2,+)}+2\phi_{(+2,-)}+2\phi_{(-2,+)}+2\phi_{(-2,-)}-4\phi_{(0,+)}-4\phi_{(0,-)}\right]+\alpha^2\left[\phi_{(+2,+2)}+\phi_{(+2,-2)}+\phi_{(-2,+2)}+\phi_{(-2,-2)}-2\phi_{(0,+2)}-2\phi_{(0,-2)}\right]
$$

$$
\nabla_x^2 \phi=\frac{(1+2\alpha^2)\cdot(\phi_{(+2,0)}+\phi_{(-2,0)}-2\phi_{(0,0)})+\alpha\left[2\phi_{(+2,+)}+2\phi_{(+2,-)}+2\phi_{(-2,+)}+2\phi_{(-2,-)}-4\phi_{(0,+)}-4\phi_{(0,-)}\right]+\alpha^2\left[\phi_{(+2,+2)}+\phi_{(+2,-2)}+\phi_{(-2,+2)}+\phi_{(-2,-2)}-2\phi_{(0,+2)}-2\phi_{(0,-2)}\right]}{(2\Delta x(1+2\alpha))^2}
$$
We get the following weights for the x dircetion:
|          | -2   | -1   | 0   | +1   | +2   |
|----------|------------|------------|------------|------------|------------|
| +2 | $\alpha^2$ |0 | $-2\alpha^2$ | 0|$\alpha^2$ |
| +1 | $2\alpha$ | 0 | $-4\alpha$ | 0 | $2\alpha$ |
| 0 | $1+2\alpha^2$ | 0 | $-2(1+2\alpha^2)$ | 0 |  $1+2\alpha^2$ |
| -1 |  $2\alpha$ |0 | $-4\alpha$ | 0 |  $2\alpha$ |
| -2 | $\alpha^2$ | 0 |$-2\alpha^2$ | 0 |$\alpha^2$ |

For 2D we will get the following weights (summing the privious with the transpose):
|          | -2   | -1   | 0   | +1   | +2   |
|----------|------------|------------|------------|------------|------------|
| +2 | $2\alpha^2$ |$2\alpha$ | $1$ |$2\alpha$|$2\alpha^2$ |
| +1 | $2\alpha$ | 0 | $-4\alpha$ | 0 | $2\alpha$ |
| 0 | $1$ | $-4\alpha$ | $-4(1+2\alpha^2)$ | $-4\alpha$ |  $1$ |
| -1 |  $2\alpha$ |0 | $-4\alpha$ | 0 |  $2\alpha$ |
| -2 | $2\alpha^2$ | $2\alpha$ |$1$ | $2\alpha$ |$2\alpha^2$ |


## Diffusion laplacian 
$$
\nabla_x\cdot (A\nabla_x B) = \frac{1}{2\Delta x(1+2\alpha)}\left[(A_{(+,0)}\nabla_x B_{(+,0)}-A_{(-,0)}\nabla_x B_{(-,0)})+\alpha(A_{(+,+)}\nabla_x B_{(+,+)}- A_{(-,+)}\nabla_x B_{(-,+)})+\alpha(A_{(+,-)}\nabla_x B_{(+,-)}-A_{(-,-)}\nabla_x B_{(-,-)})\right]=
$$

$$
(A_{(+,0)}\nabla_x B_{(+,0)}-A_{(-,0)}\nabla_x B_{(-,0)})=\frac{1}{2\Delta x(1+2\alpha)}\left(A_{(+,0)}\left[(B_{(+2,0)}-B_{(0,0)})+\alpha(B_{(+2,+)}-B_{(0,+)})+\alpha(B_{(+2,-)}-B_{(0,-)})\right] - A_{(-,0)}\left[(B_{(0,0)}-B_{(-2,0)})+\alpha(B_{(0,+)}-B_{(-2,+)})+\alpha(B_{(0,-)}-B_{(-2,-)})\right]\right)
$$
$$
\alpha(A_{(+,+)}\nabla_x B_{(+,+)}- A_{(-,+)}\nabla_x B_{(-,+)})=\frac{\alpha}{2\Delta x(1+2\alpha)}(A_{(+,+)}\left[(B_{(+2,+)}-B_{(0,+)})+\alpha(B_{(+2,+2)}-B_{(0,+2)})+\alpha(B_{(+2,0)}-B_{(0,0)})\right]- A_{(-,+)}\left[(B_{(0,+)}-B_{(-2,+)})+\alpha(B_{(0,+2)}-B_{(-2,+2)})+\alpha(B_{(0,0)}-B_{(-2,0)})\right])
$$
$$
\alpha(A_{(+,-)}\nabla_x B_{(+,-)}-A_{(-,-)}\nabla_x B_{(-,-)})=\frac{\alpha}{2\Delta x(1+2\alpha)}(A_{(+,-)}\left[(B_{(+2,-)}-B_{(0,-)})+\alpha(B_{(+2,0)}-B_{(0,0)})+\alpha(B_{(+2,-2)}-B_{(0,-2)})\right]- A_{(-,-)}\left[(B_{(0,-)}-B_{(-2,-)})+\alpha(B_{(0,0)}-B_{(-2,0)})+\alpha(B_{(0,-2)}-B_{(-2,-2)})\right])
$$

## Isoderivatives Compact (Dave Hale)
### Gradient face centered
$$
\Delta x = \Delta y
$$
Top right cell center
$$
\phi^x_{(+0.5,+0.5)} = \frac{\partial\phi}{\partial x}_{(+0.5,+0.5)} = \frac{\alpha}{\Delta x}\left[(\phi_{(+,+)}-\phi_{(0,+)})+(\phi_{(+,0)}-\phi_{(0,0)})\right]
$$ 
$$
\phi^y_{(+0.5,+0.5)} = \frac{\partial\phi}{\partial y}_{(+0.5,+0.5)} = \frac{\alpha}{\Delta x}\left[(\phi_{(+,+)}-\phi_{(+,0)})+(\phi_{(0,+)}-\phi_{(0,0)})\right]
$$ 
Top left cell center

$$
\phi^x_{(-0.5,+0.5)}=\frac{\partial\phi}{\partial x}_{(-0.5,+0.5)} = \frac{\alpha}{\Delta x}\left[(\phi_{(0,+)}-\phi_{(-,+)})+(\phi_{(0,0)}-\phi_{(-,0)})\right]
$$ 
$$
\phi^y_{(-0.5,+0.5)}=\frac{\partial\phi}{\partial y}_{(-0.5,+0.5)} = \frac{\alpha}{\Delta x}\left[(\phi_{(0,+)}-\phi_{(0,0)})+(\phi_{(-,+)}-\phi_{(-,0)})\right]
$$ 
Botton right cell center
$$
\phi^x_{(+0.5,-0.5)}=\frac{\partial\phi}{\partial x}_{(+0.5,-0.5)} = \frac{\alpha}{\Delta x}\left[(\phi_{(+,0)}-\phi_{(0,0)})+(\phi_{(+,-)}-\phi_{(0,-)})\right]
$$ 
$$
\phi^y_{(+0.5,-0.5)} =\frac{\partial\phi}{\partial y}_{(+0.5,-0.5)} = \frac{\alpha}{\Delta x}\left[(\phi_{(+,0)}-\phi_{(+,-)})+(\phi_{(0,0)}-\phi_{(0,-)})\right]
$$ 
Botton left cell center
$$
\phi^x_{(-0.5,-0.5)} = \frac{\partial\phi}{\partial x}_{(-0.5,-0.5)} = \frac{\alpha}{\Delta x}\left[(\phi_{(0,0)}-\phi_{(-,0)})+(\phi_{(0,-)}-\phi_{(-,-)})\right]
$$ 
$$
\phi^y_{(-0.5,-0.5)} = \frac{\partial\phi}{\partial y}_{(-0.5,-0.5)} = \frac{\alpha}{\Delta x}\left[(\phi_{(0,0)}-\phi_{(0,-)})+(\phi_{(-,0)}-\phi_{(-,-)})\right]
$$ 


## Laplacian
$$
\nabla^2 \phi_{(0,0)} = \frac{\partial^2\phi}{\partial x^2}+\frac{\partial^2\phi}{\partial y^2}=\frac{\partial}{\partial x}(\phi^x)+\frac{\partial}{\partial y}(\phi^y)=
$$
$$
= \frac{\alpha}{\Delta x}\left[(\phi^x_{(+0.5,+0.5)}-\phi^x_{(-0.5,+0.5)})+(\phi^x_{(+0.5,-0.5)}-\phi^x_{(-0.5,-0.5)})\right] + \frac{\alpha}{\Delta x}\left[(\phi^y_{(+0.5,+0.5)}-\phi^y_{(+0.5,-0.5)})+(\phi^y_{(-0.5,+0.5)}-\phi^y_{(-0.5,-0.5)})\right]=
$$
$$
= \frac{\alpha}{\Delta x}\left[(\phi^x_{(+0.5,+0.5)}+\phi^y_{(+0.5,+0.5)})+(\phi^y_{(-0.5,+0.5)}-\phi^x_{(-0.5,+0.5)})+(\phi^x_{(+0.5,-0.5)} -\phi^y_{(+0.5,-0.5)})-(\phi^x_{(-0.5,-0.5)}+\phi^y_{(-0.5,-0.5)})\right]=
$$
$$
= \frac{\alpha^2}{(\Delta x)^2}\left[(2\phi_{(+,+)}-2\phi_{(0,0)})+(2\phi_{(-,+)}-2\phi_{(0,0)})+(2\phi_{(+,-)}-2\phi_{(0,0)})+(2\phi_{(-,-)}-2\phi_{(0,0)})\right]=
$$
$$
= \frac{(\sqrt{2}\alpha)^2}{(\Delta x)^2}\left[(\phi_{(+,+)}-\phi_{(0,0)})+(\phi_{(-,+)}-\phi_{(0,0)})+(\phi_{(+,-)}-\phi_{(0,0)})+(\phi_{(-,-)}-\phi_{(0,0)})\right]
$$