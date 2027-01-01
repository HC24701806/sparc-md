{
  const section = document.querySelector('#conformational-coverage')
  const options = section.querySelector('.system-options')
  const link = section.querySelector('.pc-diagram')
  const image = link.querySelector('img')

  options.addEventListener('click', event => {
    const button = event.target.closest('[data-system]')
    if (!button || button.getAttribute('aria-pressed') === 'true') return
    options.querySelector('[aria-pressed="true"]').setAttribute('aria-pressed', 'false')
    button.setAttribute('aria-pressed', 'true')

    const system = button.dataset.system
    link.href = 'pc/' + system + '.svg?v=3'
    image.alt = 'Principal component plots for ' + system +
      ' comparing SPARC-MD-EDM, SPARC-MD, BioKinema, and ConfRover with reference MD.'
    image.src = link.href
  })
}
