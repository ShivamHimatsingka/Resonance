import AppKit

// Draws the Resonance app icon: a dark rounded square with a decaying resonance waveform.
func render(size: Int) -> Data {
    let s = CGFloat(size)
    let rep = NSBitmapImageRep(bitmapDataPlanes: nil, pixelsWide: size, pixelsHigh: size, bitsPerSample: 8, samplesPerPixel: 4,
                               hasAlpha: true, isPlanar: false, colorSpaceName: .deviceRGB, bytesPerRow: 0, bitsPerPixel: 0)!
    NSGraphicsContext.saveGraphicsState()
    NSGraphicsContext.current = NSGraphicsContext(bitmapImageRep: rep)
    let rect = NSRect(x: s * 0.06, y: s * 0.06, width: s * 0.88, height: s * 0.88)
    let path = NSBezierPath(roundedRect: rect, xRadius: s * 0.2, yRadius: s * 0.2)
    NSGradient(colors: [NSColor(red: 0.07, green: 0.09, blue: 0.14, alpha: 1), NSColor(red: 0.03, green: 0.04, blue: 0.07, alpha: 1)])!.draw(in: path, angle: -90)
    NSColor(white: 1, alpha: 0.08).setStroke(); path.lineWidth = s * 0.006; path.stroke()
    // decaying sine (resonance ring-down)
    let wave = NSBezierPath()
    let steps = 400
    for i in 0...steps {
        let t = CGFloat(i) / CGFloat(steps)
        let x = rect.minX + rect.width * (0.08 + 0.84 * t)
        let env = exp(-3.2 * t) * 0.9 + 0.04
        let y = rect.midY + sin(t * 2 * .pi * 7.5) * env * rect.height * 0.36
        i == 0 ? wave.move(to: NSPoint(x: x, y: y)) : wave.line(to: NSPoint(x: x, y: y))
    }
    wave.lineWidth = s * 0.028; wave.lineCapStyle = .round; wave.lineJoinStyle = .round
    NSGraphicsContext.current?.cgContext.setShadow(offset: .zero, blur: s * 0.05, color: NSColor(red: 0.1, green: 0.85, blue: 1, alpha: 0.8).cgColor)
    NSColor(red: 0.10, green: 0.85, blue: 1.0, alpha: 1).setStroke(); wave.stroke()
    NSGraphicsContext.restoreGraphicsState()
    return rep.representation(using: .png, properties: [:])!
}

let out = CommandLine.arguments[1]
try? FileManager.default.createDirectory(atPath: out, withIntermediateDirectories: true)
for (name, px) in [("icon_16x16", 16), ("icon_16x16@2x", 32), ("icon_32x32", 32), ("icon_32x32@2x", 64), ("icon_128x128", 128),
                   ("icon_128x128@2x", 256), ("icon_256x256", 256), ("icon_256x256@2x", 512), ("icon_512x512", 512), ("icon_512x512@2x", 1024)] {
    try! render(size: px).write(to: URL(fileURLWithPath: "\(out)/\(name).png"))
}
