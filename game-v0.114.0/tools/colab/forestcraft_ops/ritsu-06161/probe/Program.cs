using System.Reflection;
using System.Reflection.Metadata;
using System.Reflection.PortableExecutable;
using System.Security.Cryptography;
using System.Text.Json;

var identities = args.Select(path =>
{
    var identity = AssemblyName.GetAssemblyName(path);
    using var stream = File.OpenRead(path);
    string digest = Convert.ToHexString(SHA256.HashData(stream)).ToLowerInvariant();
    stream.Position = 0;
    using var pe = new PEReader(stream);
    var metadata = pe.GetMetadataReader();
    return new { path, name = identity.Name, version = identity.Version?.ToString(),
        mvid = metadata.GetGuid(metadata.GetModuleDefinition().Mvid), sha256 = digest };
});
Console.WriteLine(JsonSerializer.Serialize(identities));
