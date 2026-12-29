namespace ProfilerDataExporter
{
    public class BaseFactory<T> : IFactory<T>
        where T : new()
    {
        public T Create()
        {
            return new T();
        }
    }
}

