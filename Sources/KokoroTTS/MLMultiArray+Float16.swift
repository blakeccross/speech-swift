import Accelerate
import CoreML

extension MLMultiArray {
    /// `count` float16 elements starting at `offset`, widened to `Float`.
    ///
    /// Swift's `Float16` type is unavailable on Intel Macs, so this reads the raw half-precision
    /// bits and converts them with vImage, which works on every architecture.
    func float16Values(offset: Int = 0, count: Int) -> [Float] {
        precondition(dataType == .float16, "float16Values requires a float16 array")
        var values = [Float](repeating: 0, count: count)
        guard count > 0 else { return values }
        let source = dataPointer.advanced(by: offset * MemoryLayout<UInt16>.stride)
        values.withUnsafeMutableBufferPointer { destination in
            var sourceBuffer = vImage_Buffer(
                data: source, height: 1, width: vImagePixelCount(count),
                rowBytes: count * MemoryLayout<UInt16>.stride)
            var destinationBuffer = vImage_Buffer(
                data: destination.baseAddress, height: 1, width: vImagePixelCount(count),
                rowBytes: count * MemoryLayout<Float>.stride)
            vImageConvert_Planar16FtoPlanarF(&sourceBuffer, &destinationBuffer, vImage_Flags(kvImageNoFlags))
        }
        return values
    }
}
