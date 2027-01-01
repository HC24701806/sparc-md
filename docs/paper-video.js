{
  const video = document.querySelector('.paper-video')
  if (video) {
    const source = video.dataset.src
    fetch(source)
      .then(response => {
        if (!response.ok) throw new Error(`Video request failed (${response.status})`)
        return response.blob()
      })
      .then(blob => {
        // Serve seeks from the complete file even when the host ignores Range requests.
        const url = URL.createObjectURL(blob)
        video.addEventListener('error', () => {
          URL.revokeObjectURL(url)
          video.src = source
        }, {once: true})
        video.src = url
      })
      .catch(() => { video.src = source })
  }
}
