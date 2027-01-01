{
  const viewer = document.querySelector('.trajectory-viewer')
  const slider = viewer.querySelector('#trajectory-slider')
  const clock = viewer.querySelector('#trajectory-clock')
  const play = viewer.querySelector('#trajectory-play')
  const videos = [...viewer.querySelectorAll('video')]
  const plot = viewer.querySelector('#energy-plot')
  const bars = [...viewer.querySelectorAll('.trajectory-bar-row')]
  const picker = document.querySelector('.system-picker')
  const options = picker.querySelector('.system-options')
  const status = viewer.querySelector('#trajectory-status')
  const errorMessage = viewer.querySelector('#trajectory-error')
  const modelNames = videos.map(video => video.previousElementSibling.textContent)
  let selection
  let clipUrls = []
  let updateEnergy
  const framesPerSecond = 12
  const lastFrame = Number(slider.max)
  let playback = 0
  let playing = false

  function pause() {
    playing = false
    cancelAnimationFrame(playback)
    videos.forEach(video => video.pause())
    play.textContent = 'Play'
  }

  function seek(frame) {
    videos.forEach(video => { video.currentTime = (frame + 0.5) / framesPerSecond })
    updateReadouts(frame)
  }

  function updateReadouts(frame) {
    slider.value = frame
    clock.textContent = frame + ' ns'
    slider.setAttribute('aria-valuetext', clock.textContent)
    updateEnergy(frame)
  }

  function createEnergyChart(data) {
    plot.replaceChildren()
    function append(tag, attributes, text = '') {
      const element = document.createElementNS(plot.namespaceURI, tag)
      for (const [name, value] of Object.entries(attributes)) element.setAttribute(name, value)
      element.textContent = text
      plot.append(element)
      return element
    }

    // Each trajectory has its own baseline at the first energy sample (1 ns).
    const changes = Object.fromEntries(Object.entries(data).map(([model, {lowess}]) =>
      [model, lowess.map(value => value - lowess[0])]
    ))
    const scale = 500
    const transform = delta => Math.sign(delta) * Math.log1p(Math.abs(delta) / scale)
    const inverse = level => Math.sign(level) * scale * Math.expm1(Math.abs(level))
    const energies = Object.values(changes).flat()
    const bottom = transform(Math.min(...energies))
    const top = transform(Math.max(...energies))
    const x = frame => 48 + frame * 2.39
    const y = value => 183 - 161 * (transform(value) - bottom) / (top - bottom)
    const label = (x, y, text, anchor = 'middle') =>
      append('text', {x, y, 'text-anchor': anchor}, text)
    label(48, 8, 'ΔE (kJ/mol)', 'start')
    const ticks = Array.from({length: 5}, (_, i) => bottom + (top - bottom) * i / 4)
    ticks[Math.round(-bottom * 4 / (top - bottom))] = 0
    for (const level of ticks) {
      const value = inverse(level)
      const height = y(value)
      append('line', {x1: 48, x2: 287, y1: height, y2: height, stroke: '#e1e8f0'})
      label(44, height + 3, Math.abs(value) < 100000 ? Math.round(value) : value.toExponential(1).replace('e+', 'e'), 'end')
    }
    for (const time of [0, 25, 50, 75, 100]) label(x(time), 197, time)
    label(168, 214, 'Time (ns)')

    const guide = append('line', {y1: 22, y2: 183, stroke: '#8494a8', 'stroke-dasharray': '3 2'})
    const clip = append('clipPath', {id: 'energy-bounds'})
    const reveal = append('rect', {x: x(0), y: 20, width: 0, height: 165})
    clip.append(reveal)
    const curves = append('g', {'clip-path': 'url(#energy-bounds)'})
    function drawSeries(lowess, color, dashed = false) {
      const points = lowess.map((value, i) => x(i + 1) + ',' + y(value)).join(' ')
      const line = append('polyline', {
        points, stroke: color, fill: 'none', 'stroke-width': 2.1,
        'stroke-dasharray': dashed ? '4 2' : 'none'
      })
      const dot = append('circle', {r: 3, stroke: 'white', fill: color})
      curves.append(line)
      return {lowess, dot}
    }

    const series = bars.map(row => {
      const color = getComputedStyle(row).getPropertyValue('--bar-color').trim()
      return drawSeries(changes[row.dataset.model], color)
    })
    series.push(drawSeries(changes.MD, '#344354', true))

    return frame => {
      reveal.setAttribute('width', x(frame) - x(0))
      guide.setAttribute('x1', x(frame))
      guide.setAttribute('x2', x(frame))
      const totals = bars.map(row => data[row.dataset.model].outlierNs.filter(time => time <= frame).length)
      const maximum = Math.max(1, ...totals)
      series.forEach(({lowess, dot}) => {
        dot.setAttribute('visibility', frame ? 'visible' : 'hidden')
        if (frame) {
          dot.setAttribute('cx', x(frame))
          dot.setAttribute('cy', y(lowess[frame - 1]))
        }
      })
      bars.forEach((row, index) => {
        row.querySelector('output').textContent = totals[index]
        row.style.setProperty('--bar-fraction', totals[index] / maximum)
      })
    }
  }

  async function fetchAsset(path, signal) {
    const response = await fetch(path, {signal})
    if (!response.ok) throw new Error('Could not load ' + path)
    return response
  }

  function loadClip(video, blob, signal) {
    const url = URL.createObjectURL(blob)
    clipUrls.push(url)
    return new Promise((resolve, reject) => {
      const listeners = new AbortController()
      function finish(error) {
        listeners.abort()
        signal.removeEventListener('abort', cancelled)
        if (error) reject(error)
        else resolve()
      }
      function cancelled() { finish(signal.reason) }
      signal.addEventListener('abort', cancelled, {once: true})
      video.addEventListener('loadedmetadata', () => finish(), {signal: listeners.signal})
      video.addEventListener('error', () => finish(video.error), {signal: listeners.signal})
      video.src = url
    })
  }

  async function selectSystem(button) {
    selection?.abort()
    selection = new AbortController()
    const {signal} = selection
    pause()
    play.disabled = true
    slider.disabled = true
    errorMessage.hidden = true
    viewer.setAttribute('aria-busy', 'true')
    options.querySelectorAll('button').forEach(option => {
      option.setAttribute('aria-pressed', String(option === button))
    })
    const system = button.dataset.system
    status.textContent = 'Loading ' + system + '…'
    slider.value = 0
    clock.textContent = '0 ns'
    slider.setAttribute('aria-valuetext', '0 ns')
    videos.forEach((video, index) => {
      video.removeAttribute('src')
      video.load()
      video.setAttribute('aria-label', modelNames[index] + ' trajectory for ' + system)
    })
    clipUrls.forEach(url => URL.revokeObjectURL(url))
    clipUrls = []
    plot.replaceChildren()
    bars.forEach(row => {
      row.style.setProperty('--bar-fraction', 0)
      row.querySelector('output').textContent = '0'
    })

    try {
      const folder = 'trajectories/' + system
      const clipVersion = ['7bwf_B', '7rm7_A'].includes(system) ? '?v=4' : ''
      // Fetch only the selected system. Blob URLs also support scrubbing on servers without byte ranges.
      const [data, ...blobs] = await Promise.all([
        fetchAsset(folder + '/energy.json?v=3', signal).then(response => response.json()),
        ...videos.map(video => fetchAsset(folder + '/' + video.dataset.model + '.mp4' + clipVersion, signal)
          .then(response => response.blob()))
      ])
      signal.throwIfAborted()
      await Promise.all(videos.map((video, index) => loadClip(video, blobs[index], signal)))
      signal.throwIfAborted()
      updateEnergy = createEnergyChart(data)
      seek(0)
      slider.disabled = false
      play.disabled = false
      status.textContent = ''
    } catch {
      if (signal.aborted) return
      status.textContent = ''
      errorMessage.hidden = false
    } finally {
      if (!signal.aborted) viewer.removeAttribute('aria-busy')
    }
  }

  slider.addEventListener('input', () => {
    pause()
    seek(Number(slider.value))
  })
  const [primary, ...followers] = videos
  function followPlayback() {
    if (!playing) return
    const frame = Math.min(lastFrame, Math.floor(primary.currentTime * framesPerSecond))
    if (frame !== Number(slider.value)) updateReadouts(frame)
    if (primary.ended) {
      pause()
      seek(lastFrame)
      return
    }
    followers.forEach(video => {
      if (Math.abs(video.currentTime - primary.currentTime) > 1 / framesPerSecond) {
        video.currentTime = primary.currentTime
      }
    })
    playback = requestAnimationFrame(followPlayback)
  }

  play.addEventListener('click', async () => {
    if (playing) {
      const frame = Number(slider.value)
      pause()
      seek(frame)
      return
    }
    if (Number(slider.value) === lastFrame) seek(0)
    const activeSelection = selection
    playing = true
    play.textContent = 'Pause'
    try {
      await Promise.all(videos.map(video => video.play()))
      if (activeSelection === selection && playing) playback = requestAnimationFrame(followPlayback)
    } catch (error) {
      if (activeSelection !== selection || !playing) return
      pause()
      viewer.querySelector('#trajectory-error').hidden = false
    }
  })

  options.addEventListener('click', event => {
    const button = event.target.closest('[data-system]')
    if (!button) return
    button.scrollIntoView({block: 'nearest', inline: 'nearest'})
    selectSystem(button)
  })
  picker.querySelectorAll('[data-scroll]').forEach(button => {
    button.addEventListener('click', () => {
      options.scrollBy({left: Number(button.dataset.scroll) * options.clientWidth * 0.8, behavior: 'smooth'})
    })
  })
  const initial = options.querySelector('[aria-pressed="true"]')
  options.scrollLeft = Math.max(0, initial.getBoundingClientRect().left -
    options.getBoundingClientRect().left - (options.clientWidth - initial.offsetWidth) / 2)
  selectSystem(initial)
}
